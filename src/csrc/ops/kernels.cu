/*
 * Kernels of the streamed convolution that BART has no single pass for.
 *
 * A coefficient goes into the transform multiplied by the set's linear phase
 * and by the coil's sensitivity, and comes out of it multiplied by the
 * conjugates of both and added to the answer.  BART applies the phase in one
 * pass and the sensitivity in another, and each pass over a 256^3 volume
 * reads and writes it whole.  These do both in one: three streams over the
 * volume on the way in, four on the way out.  Where cuFFT can run them
 * inside the transforms (fft_callbacks.cu) they run there, and these serve
 * where it cannot.
 */
#include <cuda_runtime_api.h>
#include <cuComplex.h>
#include <math.h>
#include <stdbool.h>

#include "misc/misc.h"

#include "num/gpukrnls_misc.h"
#include "num/gpuops.h"

#include "coset.cuh"

/* dst = src * map * phase */
__global__ static void kern_phase_map_in(struct phase_conf c, cuFloatComplex* dst,
		const cuFloatComplex* src, const cuFloatComplex* map)
{
	int startX = threadIdx.x + blockDim.x * blockIdx.x;
	int strideX = blockDim.x * gridDim.x;
	int startY = threadIdx.y + blockDim.y * blockIdx.y;
	int strideY = blockDim.y * gridDim.y;
	int startZ = threadIdx.z + blockDim.z * blockIdx.z;
	int strideZ = blockDim.z * gridDim.z;

	for (bart_dim_t z = startZ; z < c.dims[2]; z += strideZ)
		for (bart_dim_t y = startY; y < c.dims[1]; y += strideY)
			for (bart_dim_t x = startX; x < c.dims[0]; x += strideX) {

				bart_dim_t idx = x + c.dims[0] * (y + c.dims[1] * z);

				cuFloatComplex w = cuCmulf(map[idx], phase_at(c, x, y, z, false));

				for (bart_dim_t i = 0; i < c.batch; i++)
					dst[idx + i * c.tot] = cuCmulf(src[idx + i * c.tot], w);
			}
}

/* dst += src * conj(map) * conj(phase) */
__global__ static void kern_phase_map_out(struct phase_conf c, cuFloatComplex* dst,
		const cuFloatComplex* src, const cuFloatComplex* map)
{
	int startX = threadIdx.x + blockDim.x * blockIdx.x;
	int strideX = blockDim.x * gridDim.x;
	int startY = threadIdx.y + blockDim.y * blockIdx.y;
	int strideY = blockDim.y * gridDim.y;
	int startZ = threadIdx.z + blockDim.z * blockIdx.z;
	int strideZ = blockDim.z * gridDim.z;

	for (bart_dim_t z = startZ; z < c.dims[2]; z += strideZ)
		for (bart_dim_t y = startY; y < c.dims[1]; y += strideY)
			for (bart_dim_t x = startX; x < c.dims[0]; x += strideX) {

				bart_dim_t idx = x + c.dims[0] * (y + c.dims[1] * z);

				cuFloatComplex w = cuCmulf(cuConjf(map[idx]), phase_at(c, x, y, z, true));

				for (bart_dim_t i = 0; i < c.batch; i++)
					dst[idx + i * c.tot] = cuCaddf(dst[idx + i * c.tot], cuCmulf(src[idx + i * c.tot], w));
			}
}

extern "C" void bartorch_cuda_phase_map_in(int N, const bart_dim_t dims[], const float shift[3], float scale,
		_Complex float* dst, const _Complex float* src, const _Complex float* map)
{
	struct phase_conf c = phase_setup(N, dims, shift, scale);

	const void* func = (const void*)kern_phase_map_in;

	kern_phase_map_in<<<getGridSize3(c.dims, func), getBlockSize3(c.dims, func), 0, cuda_get_stream()>>>(
			c, (cuFloatComplex*)dst, (const cuFloatComplex*)src, (const cuFloatComplex*)map);

	CUDA_KERNEL_ERROR;
}

extern "C" void bartorch_cuda_phase_map_out(int N, const bart_dim_t dims[], const float shift[3], float scale,
		_Complex float* dst, const _Complex float* src, const _Complex float* map)
{
	struct phase_conf c = phase_setup(N, dims, shift, scale);

	const void* func = (const void*)kern_phase_map_out;

	kern_phase_map_out<<<getGridSize3(c.dims, func), getBlockSize3(c.dims, func), 0, cuda_get_stream()>>>(
			c, (cuFloatComplex*)dst, (const cuFloatComplex*)src, (const cuFloatComplex*)map);

	CUDA_KERNEL_ERROR;
}

/* Gather and scatter over the places the samples reach, found through the
 * mask and counts of coset.cuh.  A scatter writes zeros everywhere else, which
 * is what the transform that follows it needs to see there. */
__global__ static void kern_gather(bart_dim_t V, const unsigned int* mask, const int* prefix,
		cuFloatComplex* dst, const cuFloatComplex* src)
{
	bart_dim_t start = threadIdx.x + (bart_dim_t)blockDim.x * blockIdx.x;
	bart_stride_t stride = (bart_dim_t)blockDim.x * gridDim.x;

	for (bart_dim_t i = start; i < V; i += stride) {

		bart_dim_t j = kept_at(mask, prefix, i);

		if (0 <= j)
			dst[j] = src[i];
	}
}

__global__ static void kern_scatter(bart_dim_t V, const unsigned int* mask, const int* prefix,
		cuFloatComplex* dst, const cuFloatComplex* src)
{
	bart_dim_t start = threadIdx.x + (bart_dim_t)blockDim.x * blockIdx.x;
	bart_stride_t stride = (bart_dim_t)blockDim.x * gridDim.x;

	for (bart_dim_t i = start; i < V; i += stride) {

		bart_dim_t j = kept_at(mask, prefix, i);

		dst[i] = (0 <= j) ? src[j] : make_cuFloatComplex(0.f, 0.f);
	}
}

static dim3 grid_for(bart_dim_t n)
{
	bart_dim_t blocks = (n + 255) / 256;

	return dim3((unsigned int)((blocks < 65535) ? blocks : 65535));
}

extern "C" void bartorch_cuda_gather(bart_dim_t V, const unsigned int* mask, const int* prefix,
		_Complex float* dst, const _Complex float* src)
{
	kern_gather<<<grid_for(V), 256, 0, cuda_get_stream()>>>(V, mask, prefix, (cuFloatComplex*)dst, (const cuFloatComplex*)src);

	CUDA_KERNEL_ERROR;
}

extern "C" void bartorch_cuda_scatter(bart_dim_t V, const unsigned int* mask, const int* prefix,
		_Complex float* dst, const _Complex float* src)
{
	kern_scatter<<<grid_for(V), 256, 0, cuda_get_stream()>>>(V, mask, prefix, (cuFloatComplex*)dst, (const cuFloatComplex*)src);

	CUDA_KERNEL_ERROR;
}

/* BART's inverse fftmod at index `j` of an axis `n` long: exp(-2 pi i r), with
 * r the fractional part of (j - c/2) c / n and c = n/2.  Kept in integers --
 * (2j - c) c modulo 2n -- so that the quarter turns BART writes out exactly
 * come out exact here too. */
__device__ static inline cuFloatComplex ifftmod_at(int n, int j)
{
	if (n <= 1)
		return make_cuFloatComplex(1.f, 0.f);

	/* On an axis a multiple of four long every factor is a sign: (-1)^j,
	 * negated once more where the axis is not a multiple of eight. */
	if (0 == n % 4)
		return make_cuFloatComplex((((j & 1) ? -1.f : 1.f) * ((0 == n % 8) ? 1.f : -1.f)), 0.f);

	int c = n / 2;
	int num = ((2 * j - c) * c) % (2 * n);

	if (num < 0)
		num += 2 * n;

	float si;
	float co;
	sincospif(-(float)num / (float)n, &si, &co);

	return make_cuFloatComplex(co, si);
}

/* `x` times `scale` and, along each of the first three axes, the inverse
 * fftmod of an axis `grid[a]` long at the array's own index plus `off[a]`:
 * what the centred transforms of a padded kernel put on around their
 * transforms.  Every axis after the third is a batch the same factor
 * multiplies. */
__global__ static void kern_modulate(unsigned int d0, unsigned int d1, unsigned int d2, bart_dim_t rest,
		int g0, int g1, int g2, int o0, int o1, int o2, float scale, cuFloatComplex* x)
{
	unsigned int vol = d0 * d1 * d2;
	unsigned int start = threadIdx.x + blockDim.x * blockIdx.x;
	unsigned int stride = blockDim.x * gridDim.x;

	for (unsigned int i = start; i < vol; i += stride) {

		unsigned int bc = i / d0;

		cuFloatComplex f = cuCmulf(ifftmod_at(g0, (int)(i - bc * d0) + o0),
				cuCmulf(ifftmod_at(g1, (int)(bc % d1) + o1), ifftmod_at(g2, (int)(bc / d1) + o2)));

		f = make_cuFloatComplex(scale * f.x, scale * f.y);

		for (bart_dim_t r = 0; r < rest; r++)
			x[i + r * vol] = cuCmulf(x[i + r * vol], f);
	}
}

extern "C" void bartorch_cuda_modulate(const bart_dim_t dims[3], bart_dim_t rest, const bart_dim_t grid[3], const bart_stride_t off[3],
		float scale, _Complex float* x)
{
	bart_dim_t vol = dims[0] * dims[1] * dims[2];

	kern_modulate<<<grid_for(vol), 256, 0, cuda_get_stream()>>>((unsigned int)dims[0], (unsigned int)dims[1],
			(unsigned int)dims[2], rest, (int)grid[0], (int)grid[1], (int)grid[2],
			(int)off[0], (int)off[1], (int)off[2], scale, (cuFloatComplex*)x);

	CUDA_KERNEL_ERROR;
}

/* `src` times `scale` and BART's fftmod -- its inverse with `inverse` -- along
 * those of the first three axes `g0`, `g1` and `g2` are not one, into `dst`,
 * which may be `src`.  BART computes the factor in double precision for every
 * element; here it is computed once per voxel, a sign on an axis a multiple
 * of four long, and every axis after the third is a batch it multiplies. */
__global__ static void kern_fftmod(unsigned int d0, unsigned int d1, unsigned int d2, bart_dim_t rest,
		int g0, int g1, int g2, bool inverse, float scale, cuFloatComplex* dst, const cuFloatComplex* src)
{
	unsigned int vol = d0 * d1 * d2;
	unsigned int start = threadIdx.x + blockDim.x * blockIdx.x;
	unsigned int stride = blockDim.x * gridDim.x;

	for (unsigned int i = start; i < vol; i += stride) {

		unsigned int bc = i / d0;

		cuFloatComplex f = cuCmulf(ifftmod_at(g0, (int)(i - bc * d0)),
				cuCmulf(ifftmod_at(g1, (int)(bc % d1)), ifftmod_at(g2, (int)(bc / d1))));

		f = make_cuFloatComplex(scale * f.x, (inverse ? scale : -scale) * f.y);

		for (bart_dim_t r = 0; r < rest; r++)
			dst[i + r * vol] = cuCmulf(src[i + r * vol], f);
	}
}

extern "C" void bartorch_cuda_fftmod(const bart_dim_t dims[3], bart_dim_t rest, uint64_t flags, int inverse,
		float scale, _Complex float* dst, const _Complex float* src)
{
	bart_dim_t vol = dims[0] * dims[1] * dims[2];
	int g[3];

	for (int a = 0; a < 3; a++)
		g[a] = (0 != ((flags >> a) & 1)) ? (int)dims[a] : 1;

	kern_fftmod<<<grid_for(vol), 256, 0, cuda_get_stream()>>>((unsigned int)dims[0], (unsigned int)dims[1],
			(unsigned int)dims[2], rest, g[0], g[1], g[2], 0 != inverse, scale,
			(cuFloatComplex*)dst, (const cuFloatComplex*)src);

	CUDA_KERNEL_ERROR;
}

/* A coil's gathered coefficients contracted, in place, against a real
 * function kept as the upper triangle of a symmetric matrix.
 *
 * At a kept location the coefficients meet only each other: they are read,
 * multiplied by the matrix, and written back over themselves, so there is no
 * second bank and nothing to clear or copy back.  Entry (i, j), i <= j, of the
 * matrix at location l is `mat[(i + j (j + 1) / 2) L + l]`, the order
 * `hermite_to_uppertriag` lays the function's entries out in. */
enum { CONTRACT_MAX = 16 };

__global__ static void kern_contract_upper_real(bart_dim_t L, int R, cuFloatComplex* bank, const float* mat)
{
	bart_dim_t start = threadIdx.x + (bart_dim_t)blockDim.x * blockIdx.x;
	bart_stride_t stride = (bart_dim_t)blockDim.x * gridDim.x;

	for (bart_dim_t l = start; l < L; l += stride) {

		cuFloatComplex in[CONTRACT_MAX];

		for (int c = 0; c < R; c++)
			in[c] = bank[c * L + l];

		for (int r = 0; r < R; r++) {

			float re = 0.f;
			float im = 0.f;

			for (int c = 0; c < R; c++) {

				int lo = (r < c) ? r : c;
				int hi = (r < c) ? c : r;
				float m = mat[(bart_dim_t)(lo + hi * (hi + 1) / 2) * L + l];

				re += m * in[c].x;
				im += m * in[c].y;
			}

			bank[r * L + l] = make_cuFloatComplex(re, im);
		}
	}
}

extern "C" int bartorch_cuda_contract_upper_real(bart_dim_t L, int R, _Complex float* bank, const float* mat)
{
	if ((R < 1) || (R > CONTRACT_MAX))
		return -1;

	kern_contract_upper_real<<<grid_for(L), 256, 0, cuda_get_stream()>>>(L, R, (cuFloatComplex*)bank, mat);

	CUDA_KERNEL_ERROR;

	return 0;
}


/* A coil's gathered spectrum under a Cartesian normal, laid out with the
 * coefficients slowest, the batch next and the kept places fastest,
 * multiplied at each place by that place's coefficients-by-coefficients
 * kernel and written back over itself.  The kernel is Hermitian and kept as
 * its upper triangle: entry (i, j), i <= j, at place l is at
 * `(i + j (j + 1) / 2) L + l`, real floats with `real`, complex pairs
 * otherwise; the kernel varies over the transformed plane only, so every
 * batch reads the same one. */
__global__ static void kern_contract_grid(bart_dim_t L, bart_dim_t B, int R, cuFloatComplex* bank, const float* K, int real)
{
	bart_dim_t start = threadIdx.x + (bart_dim_t)blockDim.x * blockIdx.x;
	bart_stride_t stride = (bart_dim_t)blockDim.x * gridDim.x;
	bart_dim_t n = L * B;
	const cuFloatComplex* Kc = (const cuFloatComplex*)K;

	for (bart_dim_t i = start; i < n; i += stride) {

		bart_dim_t l = i % L;

		cuFloatComplex in[CONTRACT_MAX];

		for (int c = 0; c < R; c++)
			in[c] = bank[c * n + i];

		for (int r = 0; r < R; r++) {

			cuFloatComplex acc = make_cuFloatComplex(0.f, 0.f);

			for (int c = 0; c < R; c++) {

				int lo = (r < c) ? r : c;
				int hi = (r < c) ? c : r;
				bart_dim_t at = (bart_dim_t)(lo + hi * (hi + 1) / 2) * L + l;
				cuFloatComplex k;

				if (real) {

					k = make_cuFloatComplex(K[at], 0.f);

				} else {

					k = Kc[at];

					if (r > c)
						k = cuConjf(k);
				}

				acc = cuCaddf(acc, cuCmulf(k, in[c]));
			}

			bank[r * n + i] = acc;
		}
	}
}

extern "C" int bartorch_cuda_contract_grid(bart_dim_t L, bart_dim_t B, int R, _Complex float* bank, const float* K, int real)
{
	if ((R < 1) || (R > CONTRACT_MAX))
		return -1;

	kern_contract_grid<<<grid_for(L * B), 256, 0, cuda_get_stream()>>>(L, B, R, (cuFloatComplex*)bank, K, real);

	CUDA_KERNEL_ERROR;

	return 0;
}

/* Between a Cartesian encoding's gathered spectrum and the table of samples a
 * sampled-only acquisition keeps (grid.c).  A table entry is a phase-encode
 * place of a frame with the readout along it; the spectrum holds each
 * coefficient's kept places, once per batch where the readout is not
 * transformed.  The spectrum carries the centring the transform's input
 * does; the table carries the output's as well, which is the same phase. */
struct bartorch_grid_axes {

	unsigned int pstr[3];		/* an axis's stride in the transformed plane, 0 if it is not transformed */
	unsigned int bstr[3];		/* its stride in the batch, 0 if it is transformed or one */
	const cuFloatComplex* mod[3];	/* the centring of a transformed axis, NULL otherwise */
};

/* Where coordinates `c` (x, y, z) sit in the spectrum, or -1, and the
 * centring there. */
__device__ static inline bart_dim_t grid_spectrum_at(const struct bartorch_grid_axes* ax, bart_dim_t L,
		const unsigned int* mask, const int* prefix, const bart_dim_t c[3], cuFloatComplex* mod)
{
	bart_dim_t place = 0;
	bart_dim_t batch = 0;
	cuFloatComplex m = make_cuFloatComplex(1.f, 0.f);

	for (int a = 0; a < 3; a++) {

		if (0 != ax->pstr[a]) {

			place += c[a] * (bart_dim_t)ax->pstr[a];
			m = cuCmulf(m, ax->mod[a][c[a]]);

		} else if (0 != ax->bstr[a]) {

			batch += c[a] * (bart_dim_t)ax->bstr[a];
		}
	}

	*mod = m;

	bart_dim_t j = kept_at(mask, prefix, place);

	return (0 > j) ? -1 : batch * L + j;
}

/* table[e X + x] = W[e] * centring * sum_r B[t R + r] bank[r per + at(x0 + x, place of e)],
 * with t = e / S, zero for a padding entry.  B NULL is one coefficient, W
 * NULL no weights; a place's coordinates are (z, y, x0). */
__global__ static void kern_bank_to_table(bart_dim_t E, bart_dim_t X, bart_dim_t S, int R, bart_dim_t L, bart_dim_t per,
		const int* entry_u, const int* u_coord, const unsigned int* mask, const int* prefix,
		struct bartorch_grid_axes ax, const cuFloatComplex* B, const cuFloatComplex* W,
		const cuFloatComplex* bank, cuFloatComplex* table)
{
	bart_dim_t start = threadIdx.x + (bart_dim_t)blockDim.x * blockIdx.x;
	bart_stride_t stride = (bart_dim_t)blockDim.x * gridDim.x;
	bart_dim_t n = E * X;

	for (bart_dim_t i = start; i < n; i += stride) {

		bart_dim_t e = i / X;
		bart_dim_t u = entry_u[e];

		cuFloatComplex acc = make_cuFloatComplex(0.f, 0.f);

		if (0 <= u) {

			bart_dim_t c[3] = { u_coord[3 * u + 2] + i - e * X, u_coord[3 * u + 1], u_coord[3 * u] };

			cuFloatComplex m;
			bart_dim_t at = grid_spectrum_at(&ax, L, mask, prefix, c, &m);

			if (NULL != W)
				m = cuCmulf(m, W[e]);

			if (0 <= at) {

				bart_dim_t t = e / S;

				for (int r = 0; r < R; r++) {

					cuFloatComplex v = bank[r * per + at];

					acc = cuCaddf(acc, (NULL == B) ? v : cuCmulf(B[t * R + r], v));
				}

				acc = cuCmulf(acc, m);
			}
		}

		table[i] = acc;
	}
}

/* The adjoint: bank[r per + at(x0 + x, u)] = conj(centring) * sum over the
 * entries e of place u of conj(W[e] B[t R + r]) table[e X + x].  Each (u, x)
 * is its own place of the spectrum, so no two threads write the same one. */
__global__ static void kern_table_to_bank(bart_dim_t U, bart_dim_t X, bart_dim_t S, int R, bart_dim_t L, bart_dim_t per,
		const int* csr_start, const int* csr, const int* u_coord, const unsigned int* mask, const int* prefix,
		struct bartorch_grid_axes ax, const cuFloatComplex* B, const cuFloatComplex* W,
		cuFloatComplex* bank, const cuFloatComplex* table)
{
	bart_dim_t start = threadIdx.x + (bart_dim_t)blockDim.x * blockIdx.x;
	bart_stride_t stride = (bart_dim_t)blockDim.x * gridDim.x;
	bart_dim_t n = U * X;

	for (bart_dim_t i = start; i < n; i += stride) {

		bart_dim_t u = i / X;
		bart_dim_t x = i - u * X;
		bart_dim_t c[3] = { u_coord[3 * u + 2] + x, u_coord[3 * u + 1], u_coord[3 * u] };

		cuFloatComplex m;
		bart_dim_t at = grid_spectrum_at(&ax, L, mask, prefix, c, &m);

		if (0 > at)
			continue;

		m = cuConjf(m);

		for (int r = 0; r < R; r++) {

			cuFloatComplex acc = make_cuFloatComplex(0.f, 0.f);

			for (bart_dim_t k = csr_start[u]; k < csr_start[u + 1]; k++) {

				bart_dim_t e = csr[k];
				cuFloatComplex v = table[e * X + x];

				if (NULL != W)
					v = cuCmulf(cuConjf(W[e]), v);

				acc = cuCaddf(acc, (NULL == B) ? v : cuCmulf(cuConjf(B[(e / S) * R + r]), v));
			}

			bank[r * per + at] = cuCmulf(acc, m);
		}
	}
}

extern "C" void bartorch_cuda_bank_to_table(bart_dim_t E, bart_dim_t X, bart_dim_t S, int R, bart_dim_t L, bart_dim_t per,
		const int* entry_u, const int* u_coord, const unsigned int* mask, const int* prefix,
		const struct bartorch_grid_axes* ax, const _Complex float* B, const _Complex float* W,
		const _Complex float* bank, _Complex float* table)
{
	kern_bank_to_table<<<grid_for(E * X), 256, 0, cuda_get_stream()>>>(E, X, S, R, L, per, entry_u, u_coord,
			mask, prefix, *ax, (const cuFloatComplex*)B, (const cuFloatComplex*)W,
			(const cuFloatComplex*)bank, (cuFloatComplex*)table);

	CUDA_KERNEL_ERROR;
}

extern "C" void bartorch_cuda_table_to_bank(bart_dim_t U, bart_dim_t X, bart_dim_t S, int R, bart_dim_t L, bart_dim_t per,
		const int* csr_start, const int* csr, const int* u_coord, const unsigned int* mask, const int* prefix,
		const struct bartorch_grid_axes* ax, const _Complex float* B, const _Complex float* W,
		_Complex float* bank, const _Complex float* table)
{
	kern_table_to_bank<<<grid_for(U * X), 256, 0, cuda_get_stream()>>>(U, X, S, R, L, per, csr_start, csr, u_coord,
			mask, prefix, *ax, (const cuFloatComplex*)B, (const cuFloatComplex*)W,
			(cuFloatComplex*)bank, (const cuFloatComplex*)table);

	CUDA_KERNEL_ERROR;
}

/* The front of a wave encoding (grid.c): a coefficient times a coil's
 * sensitivity, zero-filled along the readout from `sx` to `wx` about the
 * centre, and its adjoint.  The image is laid out as BART lays it, readout
 * fastest; `map` NULL is one. */
__global__ static void kern_pad_map(bart_dim_t sx, bart_dim_t wx, bart_dim_t rest, bart_stride_t off,
		cuFloatComplex* dst, const cuFloatComplex* src, const cuFloatComplex* map)
{
	bart_dim_t start = threadIdx.x + (bart_dim_t)blockDim.x * blockIdx.x;
	bart_stride_t stride = (bart_dim_t)blockDim.x * gridDim.x;
	bart_dim_t n = wx * rest;

	for (bart_dim_t i = start; i < n; i += stride) {

		bart_dim_t r = i / wx;
		bart_dim_t x = i - r * wx - off;

		if ((0 > x) || (x >= sx)) {

			dst[i] = make_cuFloatComplex(0.f, 0.f);
			continue;
		}

		bart_dim_t j = x + r * sx;

		dst[i] = (NULL == map) ? src[j] : cuCmulf(src[j], map[j]);
	}
}

__global__ static void kern_crop_mapc_add(bart_dim_t sx, bart_dim_t wx, bart_dim_t rest, bart_stride_t off,
		cuFloatComplex* dst, const cuFloatComplex* src, const cuFloatComplex* map)
{
	bart_dim_t start = threadIdx.x + (bart_dim_t)blockDim.x * blockIdx.x;
	bart_stride_t stride = (bart_dim_t)blockDim.x * gridDim.x;
	bart_dim_t n = sx * rest;

	for (bart_dim_t j = start; j < n; j += stride) {

		bart_dim_t r = j / sx;
		cuFloatComplex v = src[(j - r * sx) + off + r * wx];

		if (NULL != map)
			v = cuCmulf(v, cuConjf(map[j]));

		dst[j] = cuCaddf(dst[j], v);
	}
}

extern "C" void bartorch_cuda_pad_map(bart_dim_t sx, bart_dim_t wx, bart_dim_t rest, bart_stride_t off,
		_Complex float* dst, const _Complex float* src, const _Complex float* map)
{
	kern_pad_map<<<grid_for(wx * rest), 256, 0, cuda_get_stream()>>>(sx, wx, rest, off,
			(cuFloatComplex*)dst, (const cuFloatComplex*)src, (const cuFloatComplex*)map);

	CUDA_KERNEL_ERROR;
}

extern "C" void bartorch_cuda_crop_mapc_add(bart_dim_t sx, bart_dim_t wx, bart_dim_t rest, bart_stride_t off,
		_Complex float* dst, const _Complex float* src, const _Complex float* map)
{
	kern_crop_mapc_add<<<grid_for(sx * rest), 256, 0, cuda_get_stream()>>>(sx, wx, rest, off,
			(cuFloatComplex*)dst, (const cuFloatComplex*)src, (const cuFloatComplex*)map);

	CUDA_KERNEL_ERROR;
}
