/*
 * One shot's lines of a SENSE encoding, on that shot's rows of k_y only, and
 * the passes of a Fourier shear, for bartorch.tools.ShotSense.
 *
 *   read[c, z, j, x] = sum_y W[j, y] S[c, z, y, x] image[z, y, x]
 *   image[z, y, x]   = sum_c conj(S[c, z, y, x]) sum_j conj(W[j, y]) read[c, z, j, x]
 *   read[c, z, j, x] <- sum_w K[j, z, w] read[c, w, j, x]
 *
 * W is a shot's (rows, y) transform, S the (coils, z, y, x) sensitivities and
 * K[j] the sampling of row j along z, F^H diag(m_j) F.  Each coil's image is
 * made and transformed in registers, so a pass reads the sensitivities once
 * and writes nothing the size of the coil images; as torch calls, the
 * product, the transform and the sum over the coils each go through memory.
 *
 * A shear pass transforms a grid along one axis with cuFFT, multiplies the
 * spectrum by exp(-2 pi i f d) / n, or by its conjugate, with f the
 * frequency in cycles per voxel and d = moved + slope_lo n_lo + slope_hi n_hi
 * voxels, n counting voxels from the grid's centre (i - size / 2) along the
 * two other axes, lo before hi in (x, y, z), and transforms back: a shear and
 * a shift along the axis.  The phase is made where it is applied, and the
 * plans are kept from one pass to the next.  torch's transforms along y and z
 * copy the grid on either side, which cost the pass more than the transforms.
 *
 * Arrays are complex float in C order, x fastest, on the card.  Each pass runs
 * on the caller's stream; an entry point returns 0, the CUDA error of a
 * launch, or 1000 plus a cuFFT error.
 */
#include <cuda_runtime_api.h>
#include <cufft.h>

#include <mutex>

#include <stdint.h>

#include "include/bartorch.h"

namespace {
constexpr int TILE = 32;   /* x per block: a warp reads a row of x at once */
constexpr int COILS = 4;   /* coils per block of the read */
constexpr int ROWS = 32;   /* rows a pass over the sensitivities makes */
constexpr int SPAN = 32;   /* y per chunk the read stages */
constexpr int LANES = 8;   /* threads along y in a block of the spread */
constexpr int EACH = 8;    /* y per thread of the spread */

__device__ __forceinline__ float2 zero() { return make_float2(0.f, 0.f); }

__device__ __forceinline__ float2 times(float2 a, float2 b)
{
	return make_float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

/* acc += a b */
__device__ __forceinline__ void add_times(float2& acc, float2 a, float2 b)
{
	acc.x = fmaf(a.x, b.x, fmaf(-a.y, b.y, acc.x));
	acc.y = fmaf(a.x, b.y, fmaf(a.y, b.x, acc.y));
}

/* acc += conj(a) b */
__device__ __forceinline__ void add_conj_times(float2& acc, float2 a, float2 b)
{
	acc.x = fmaf(a.x, b.x, fmaf(a.y, b.y, acc.x));
	acc.y = fmaf(a.x, b.y, fmaf(-a.y, b.x, acc.y));
}

/* Stage chunk y0 of the transform's rows j0 .. j0 + ROWS and of the image's
 * tile x0 of partition z, zero off the grid. */
__device__ __forceinline__ void stage_read(float2 (*w)[SPAN], float2 (*im)[TILE], const float2* __restrict__ transform,
		const float2* __restrict__ image, int tid, int j0, int y0, int x0, int z, int ny, int nx, int rows)
{
	for (int k = tid; k < ROWS * SPAN; k += TILE * COILS) {
		int j = k / SPAN;
		int y = k % SPAN;
		w[j][y] = ((j0 + j < rows) && (y0 + y < ny)) ? transform[(int64_t)(j0 + j) * ny + y0 + y] : zero();
	}

	for (int k = tid; k < SPAN * TILE; k += TILE * COILS) {
		int y = k / TILE;
		int xx = k % TILE;
		im[y][xx] = ((y0 + y < ny) && (x0 + xx < nx)) ? image[((int64_t)z * ny + y0 + y) * nx + x0 + xx] : zero();
	}
}

/* acc[j] += sum_y w[j][y] s[y nx] im[y][tx], over the span values of y staged. */
__device__ __forceinline__ void add_chunk(float2 (&acc)[ROWS], const float2 (*w)[SPAN], const float2 (*im)[TILE],
		const float2* __restrict__ s, int tx, int span, int nx)
{
	for (int y = 0; y < span; y++) {
		float2 v = times(s[(int64_t)y * nx], im[y][tx]);
#pragma unroll
		for (int j = 0; j < ROWS; j++)
			add_times(acc[j], w[j][y], v);
	}
}

/* out[j nx] = acc[j], for the left rows that remain. */
__device__ __forceinline__ void store_rows(float2* out, const float2 (&acc)[ROWS], int left, int nx)
{
#pragma unroll
	for (int j = 0; j < ROWS; j++)
		if (j < left)
			out[(int64_t)j * nx] = acc[j];
}

/* Block (TILE, COILS): a tile of x of one partition, for COILS coils; a
 * thread keeps ROWS sums, one per row, while y passes through in chunks the
 * block stages in shared memory with the transform's columns. */
__global__ void read_rows(const float2* __restrict__ maps, const float2* __restrict__ image,
		const float2* __restrict__ transform, float2* __restrict__ read, int coils, int nz, int ny, int nx,
		int rows)
{
	__shared__ float2 w[ROWS][SPAN];
	__shared__ float2 im[SPAN][TILE];

	const int tx = threadIdx.x;
	const int tid = threadIdx.y * TILE + tx;
	const int x0 = blockIdx.x * TILE;
	const int x = x0 + tx;
	const int z = blockIdx.y;
	const int c = blockIdx.z * COILS + threadIdx.y;
	const bool live = (c < coils) && (x < nx);
	const int64_t at = ((int64_t)c * nz + z) * ny * nx + x;

	for (int j0 = 0; j0 < rows; j0 += ROWS) {
		float2 acc[ROWS];
#pragma unroll
		for (int j = 0; j < ROWS; j++)
			acc[j] = zero();

		for (int y0 = 0; y0 < ny; y0 += SPAN) {
			__syncthreads();
			stage_read(w, im, transform, image, tid, j0, y0, x0, z, ny, nx, rows);
			__syncthreads();

			if (live)
				add_chunk(acc, w, im, maps + at + (int64_t)y0 * nx, tx, min(SPAN, ny - y0), nx);
		}

		if (live)
			store_rows(read + (((int64_t)c * nz + z) * rows + j0) * nx + x, acc, rows - j0, nx);
	}
}

/* Stage the transform's rows j0 .. j0 + ROWS on the block's values of y, from
 * y0, zero off the grid. */
__device__ __forceinline__ void stage_transform(float2 (*w)[LANES * EACH], const float2* __restrict__ transform,
		int tid, int j0, int y0, int ny, int rows)
{
	for (int k = tid; k < ROWS * LANES * EACH; k += TILE * LANES) {
		int j = k / (LANES * EACH);
		int y = k % (LANES * EACH);
		w[j][y] = ((j0 + j < rows) && (y0 + y < ny)) ? transform[(int64_t)(j0 + j) * ny + y0 + y] : zero();
	}
}

/* Stage rows j0 .. j0 + ROWS of the tile x0 of one coil's partition, whose
 * row 0 at x = 0 is lines. */
__device__ __forceinline__ void stage_coil(float2 (*t)[TILE], const float2* __restrict__ lines, int tid, int j0,
		int x0, int nx, int rows)
{
	for (int k = tid; k < ROWS * TILE; k += TILE * LANES) {
		int j = k / TILE;
		int xx = k % TILE;
		t[j][xx] = ((j0 + j < rows) && (x0 + xx < nx)) ? lines[(int64_t)(j0 + j) * nx + x0 + xx] : zero();
	}
}

/* acc[k] += conj(s[y nx]) sum_j conj(w[j][y - y0]) t[j][tx], for the thread's
 * values y = y0 + ty + LANES k in the grid, where x is (live). */
__device__ __forceinline__ void add_coil(float2 (&acc)[EACH], const float2 (*w)[LANES * EACH],
		const float2 (*t)[TILE], const float2* __restrict__ s, int tx, int ty, int y0, int ny, int nx, bool live)
{
	float2 g[EACH];
#pragma unroll
	for (int k = 0; k < EACH; k++)
		g[k] = zero();

#pragma unroll 4
	for (int j = 0; j < ROWS; j++) {
		float2 v = t[j][tx];
#pragma unroll
		for (int k = 0; k < EACH; k++)
			add_conj_times(g[k], w[j][ty + LANES * k], v);
	}

	if (!live)
		return;

#pragma unroll
	for (int k = 0; k < EACH; k++) {
		int y = y0 + ty + LANES * k;

		if (y < ny)
			add_conj_times(acc[k], s[(int64_t)y * nx], g[k]);
	}
}

/* column[y nx] = acc[k], for the thread's values y = y0 + ty + LANES k in
 * the grid. */
__device__ __forceinline__ void store_column(float2* column, const float2 (&acc)[EACH], int ty, int y0, int ny,
		int nx)
{
#pragma unroll
	for (int k = 0; k < EACH; k++) {
		int y = y0 + ty + LANES * k;

		if (y < ny)
			column[(int64_t)y * nx] = acc[k];
	}
}

/* Block (TILE, LANES): a tile of x and LANES * EACH values of y of one
 * partition; coil by coil the block stages that coil's rows of the tile, each
 * thread transforms them back onto its EACH values of y and adds them times
 * the conjugate sensitivity.  Three blocks to a multiprocessor: left to
 * itself the compiler takes a few registers more and fits two. */
__global__ void __launch_bounds__(TILE * LANES, 3) spread_rows(const float2* __restrict__ maps, const float2* __restrict__ read,
		const float2* __restrict__ transform, float2* __restrict__ image, int coils, int nz, int ny, int nx,
		int rows)
{
	__shared__ float2 w[ROWS][LANES * EACH];
	__shared__ float2 t[ROWS][TILE];

	const int tx = threadIdx.x;
	const int ty = threadIdx.y;
	const int tid = ty * TILE + tx;
	const int x0 = blockIdx.x * TILE;
	const int x = x0 + tx;
	const int y0 = blockIdx.y * (LANES * EACH);
	const int z = blockIdx.z;

	float2 acc[EACH];
#pragma unroll
	for (int k = 0; k < EACH; k++)
		acc[k] = zero();

	for (int j0 = 0; j0 < rows; j0 += ROWS) {
		__syncthreads();
		stage_transform(w, transform, tid, j0, y0, ny, rows);

		for (int c = 0; c < coils; c++) {
			__syncthreads();
			stage_coil(t, read + ((int64_t)c * nz + z) * rows * nx, tid, j0, x0, nx, rows);
			__syncthreads();

			add_coil(acc, w, t, maps + ((int64_t)c * nz + z) * ny * nx + x, tx, ty, y0, ny, nx, x < nx);
		}
	}

	if (x < nx)
		store_column(image + (int64_t)z * ny * nx + x, acc, ty, y0, ny, nx);
}

/* Block (TILE, LANES): a tile of x and of y of one grid's partition, the
 * grid and partition from blockIdx.z, so no index is divided. */
__global__ void shear_ramp(float2* data, int nz, int ny, int nx, int axis, float slope_lo, float slope_hi,
		float moved, float sign, float scale)
{
	const int at[3] = { (int)(blockIdx.x * TILE + threadIdx.x), (int)(blockIdx.y * LANES + threadIdx.y),
			(int)(blockIdx.z % nz) };

	if ((at[0] >= nx) || (at[1] >= ny))
		return;

	const int size[3] = { nx, ny, nz };
	const int lo = (0 == axis) ? 1 : 0;
	const int hi = (2 == axis) ? 1 : 2;
	const int n = size[axis];
	const int k = at[axis];
	/* The transform's frequency, as torch.fft.fftfreq orders it. */
	const float f = (float)((k < (n + 1) / 2) ? k : k - n) / (float)n;
	const float d = moved + slope_lo * (float)(at[lo] - size[lo] / 2) + slope_hi * (float)(at[hi] - size[hi] / 2);

	float sn, cs;
	sincospif(-2.f * sign * f * d, &sn, &cs);
	sn *= scale;
	cs *= scale;

	float2* v = data + ((int64_t)blockIdx.z * ny + at[1]) * nx + at[0];
	float2 u = *v;
	*v = make_float2(u.x * cs - u.y * sn, u.x * sn + u.y * cs);
}

/* Block (TILE, LANES): the columns along z of a tile of x, for one coil and
 * one row j, multiplied in place by that row's (nz, nz) kernel. */
__global__ void fold_rows(float2* read, const float2* __restrict__ kernels, int nz, int rows, int nx)
{
	extern __shared__ float2 staged[];
	float2* kernel = staged;
	float2* column = staged + nz * nz;

	const int tid = threadIdx.y * TILE + threadIdx.x;
	const int x0 = blockIdx.x * TILE;
	const int x = x0 + threadIdx.x;
	const int j = blockIdx.y;
	const int64_t c = blockIdx.z;

	for (int i = tid; i < nz * nz; i += TILE * LANES)
		kernel[i] = kernels[(int64_t)j * nz * nz + i];

	for (int i = tid; i < nz * TILE; i += TILE * LANES) {
		int z = i / TILE;
		int xx = i % TILE;
		column[i] = (x0 + xx < nx) ? read[((c * nz + z) * rows + j) * nx + x0 + xx] : zero();
	}

	__syncthreads();

	if (x >= nx)
		return;

	for (int z = threadIdx.y; z < nz; z += LANES) {
		float2 acc = zero();

		for (int w = 0; w < nz; w++)
			add_times(acc, kernel[z * nz + w], column[w * TILE + threadIdx.x]);

		read[((c * nz + z) * rows + j) * nx + x] = acc;
	}
}

/* The transforms along one axis of the shear passes, kept from one pass to
 * the next: a plan transforms every line along x at once, along y the lines
 * of one partition, along z those of one grid. */
struct pass_plan {
	int64_t nz, ny, nx, lines;
	int axis;
	cufftHandle plan;
	bool made;
};

constexpr int PLANS = 16;
std::mutex plans_lock;
pass_plan plans[PLANS];
int plans_next = 0;

cufftResult plan_for(int64_t batch, int64_t nz, int64_t ny, int64_t nx, int axis, cufftHandle* out)
{
	const int64_t lines = (0 == axis) ? batch * nz * ny : 0;

	for (auto& p : plans) {
		if (p.made && (p.nz == nz) && (p.ny == ny) && (p.nx == nx) && (p.lines == lines) && (p.axis == axis)) {
			*out = p.plan;
			return CUFFT_SUCCESS;
		}
	}

	int n, stride, dist, howmany;

	switch (axis) {
	case 0: n = (int)nx; stride = 1; dist = (int)nx; howmany = (int)lines; break;
	case 1: n = (int)ny; stride = (int)nx; dist = 1; howmany = (int)nx; break;
	default: n = (int)nz; stride = (int)(ny * nx); dist = 1; howmany = (int)(ny * nx); break;
	}

	cufftHandle h;
	cufftResult r = cufftPlanMany(&h, 1, &n, &n, stride, dist, &n, stride, dist, CUFFT_C2C, howmany);

	if (CUFFT_SUCCESS != r)
		return r;

	pass_plan& slot = plans[plans_next];
	plans_next = (plans_next + 1) % PLANS;

	if (slot.made)
		cufftDestroy(slot.plan);

	slot = pass_plan{ nz, ny, nx, lines, axis, h, true };
	*out = h;

	return CUFFT_SUCCESS;
}

cufftResult transform_lines(cufftHandle plan, cufftComplex* in, cufftComplex* out, int64_t batch, int64_t nz,
		int64_t ny, int64_t nx, int axis, int direction)
{
	if (0 == axis)
		return cufftExecC2C(plan, in, out, direction);

	const int64_t count = (1 == axis) ? batch * nz : batch;
	const int64_t step = (1 == axis) ? ny * nx : nz * ny * nx;

	for (int64_t i = 0; i < count; i++) {
		cufftResult r = cufftExecC2C(plan, in + i * step, out + i * step, direction);

		if (CUFFT_SUCCESS != r)
			return r;
	}

	return CUFFT_SUCCESS;
}

bool fits(int64_t coils, int64_t nz, int64_t ny, int64_t nx, int64_t rows)
{
	return (0 < coils) && (0 < nz) && (0 < ny) && (0 < nx) && (0 < rows)
		&& (nz <= 65535) && (coils <= 2147483647LL) && (ny <= 2147483647LL) && (nx <= 2147483647LL)
		&& (rows <= 2147483647LL);
}

bool shear_fits(int64_t batch, int64_t nz, int64_t ny, int64_t nx, int axis)
{
	return (0 < batch) && fits(1, nz, ny, nx, 1) && (0 <= axis) && (axis <= 2) && (batch * nz <= 65535)
		&& ((ny + LANES - 1) / LANES <= 65535) && (batch * nz * ny * nx <= 2147483647LL);
}

/* The phase of a shear pass, on the spectra along axis of the batch of grids
 * in data, with the inverse transform's 1 / n. */
cudaError_t ramp_lines(void* data, int64_t batch, int64_t nz, int64_t ny, int64_t nx, int axis, double slope_lo,
		double slope_hi, double moved, int conjugate, cudaStream_t stream)
{
	const int64_t size[3] = { nx, ny, nz };
	dim3 block(TILE, LANES);
	dim3 grid((unsigned int)((nx + TILE - 1) / TILE), (unsigned int)((ny + LANES - 1) / LANES),
			(unsigned int)(batch * nz));

	shear_ramp<<<grid, block, 0, stream>>>((float2*)data, (int)nz, (int)ny, (int)nx, axis, (float)slope_lo,
			(float)slope_hi, (float)moved, conjugate ? -1.f : 1.f, 1.f / (float)size[axis]);

	return cudaGetLastError();
}

} /* namespace */

extern "C" {

int bartorch_rows_built(void)
{
	return 1;
}

int bartorch_rows_read(const void* maps, const void* image, const void* transform, void* read, int64_t coils,
		int64_t nz, int64_t ny, int64_t nx, int64_t rows, void* stream)
{
	if (!fits(coils, nz, ny, nx, rows) || ((coils + COILS - 1) / COILS > 65535))
		return (int)cudaErrorInvalidValue;

	dim3 block(TILE, COILS);
	dim3 grid((unsigned int)((nx + TILE - 1) / TILE), (unsigned int)nz, (unsigned int)((coils + COILS - 1) / COILS));

	read_rows<<<grid, block, 0, (cudaStream_t)stream>>>((const float2*)maps, (const float2*)image,
			(const float2*)transform, (float2*)read, (int)coils, (int)nz, (int)ny, (int)nx, (int)rows);

	return (int)cudaGetLastError();
}

int bartorch_rows_spread(const void* maps, const void* read, const void* transform, void* image, int64_t coils,
		int64_t nz, int64_t ny, int64_t nx, int64_t rows, void* stream)
{
	if (!fits(coils, nz, ny, nx, rows) || ((ny + LANES * EACH - 1) / (LANES * EACH) > 65535))
		return (int)cudaErrorInvalidValue;

	dim3 block(TILE, LANES);
	dim3 grid((unsigned int)((nx + TILE - 1) / TILE), (unsigned int)((ny + LANES * EACH - 1) / (LANES * EACH)),
			(unsigned int)nz);

	spread_rows<<<grid, block, 0, (cudaStream_t)stream>>>((const float2*)maps, (const float2*)read,
			(const float2*)transform, (float2*)image, (int)coils, (int)nz, (int)ny, (int)nx, (int)rows);

	return (int)cudaGetLastError();
}

int bartorch_rows_fold(void* read, const void* kernels, int64_t coils, int64_t nz, int64_t rows, int64_t nx,
		void* stream)
{
	const size_t shared = (size_t)(nz * nz + nz * TILE) * sizeof(float2);

	if (!fits(coils, nz, 1, nx, rows) || (rows > 65535) || (coils > 65535) || (shared > 48 * 1024))
		return (int)cudaErrorInvalidValue;

	dim3 block(TILE, LANES);
	dim3 grid((unsigned int)((nx + TILE - 1) / TILE), (unsigned int)rows, (unsigned int)coils);

	fold_rows<<<grid, block, shared, (cudaStream_t)stream>>>((float2*)read, (const float2*)kernels, (int)nz,
			(int)rows, (int)nx);

	return (int)cudaGetLastError();
}

int bartorch_shear_pass(const void* src, void* dst, int64_t batch, int64_t nz, int64_t ny, int64_t nx, int axis,
		double slope_lo, double slope_hi, double moved, int conjugate, void* stream)
{
	if (!shear_fits(batch, nz, ny, nx, axis))
		return (int)cudaErrorInvalidValue;

	cudaStream_t st = (cudaStream_t)stream;
	std::lock_guard<std::mutex> hold(plans_lock);
	cufftHandle plan;
	cufftResult r = plan_for(batch, nz, ny, nx, axis, &plan);

	if (CUFFT_SUCCESS == r)
		r = cufftSetStream(plan, st);

	if (CUFFT_SUCCESS == r)
		r = transform_lines(plan, (cufftComplex*)src, (cufftComplex*)dst, batch, nz, ny, nx, axis, CUFFT_FORWARD);

	if (CUFFT_SUCCESS != r)
		return 1000 + (int)r;

	cudaError_t e = ramp_lines(dst, batch, nz, ny, nx, axis, slope_lo, slope_hi, moved, conjugate, st);

	if (cudaSuccess != e)
		return (int)e;

	r = transform_lines(plan, (cufftComplex*)dst, (cufftComplex*)dst, batch, nz, ny, nx, axis, CUFFT_INVERSE);

	return (CUFFT_SUCCESS == r) ? 0 : 1000 + (int)r;
}

}  /* extern "C" */
