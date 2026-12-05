/*
 * The shot-row and shear-pass entry points of a build without CUDA: the
 * passes are in rows.cu, and here they report that they are absent.
 */
#include <stdint.h>

#include "include/bartorch.h"

#ifndef USE_CUDA

int bartorch_rows_built(void) { return 0; }

int bartorch_rows_read(const void* maps, const void* image, const void* transform, void* read, int64_t coils,
		int64_t nz, int64_t ny, int64_t nx, int64_t rows, void* stream)
{
	(void)maps; (void)image; (void)transform; (void)read; (void)coils; (void)nz; (void)ny; (void)nx;
	(void)rows; (void)stream;
	return -1;
}

int bartorch_rows_spread(const void* maps, const void* read, const void* transform, void* image, int64_t coils,
		int64_t nz, int64_t ny, int64_t nx, int64_t rows, void* stream)
{
	(void)maps; (void)read; (void)transform; (void)image; (void)coils; (void)nz; (void)ny; (void)nx;
	(void)rows; (void)stream;
	return -1;
}

int bartorch_rows_fold(void* read, const void* kernels, int64_t coils, int64_t nz, int64_t rows, int64_t nx,
		void* stream)
{
	(void)read; (void)kernels; (void)coils; (void)nz; (void)rows; (void)nx; (void)stream;
	return -1;
}

int bartorch_shear_pass(const void* src, void* dst, int64_t batch, int64_t nz, int64_t ny, int64_t nx, int axis,
		double slope_lo, double slope_hi, double moved, int conjugate, void* stream)
{
	(void)src; (void)dst; (void)batch; (void)nz; (void)ny; (void)nx; (void)axis; (void)slope_lo;
	(void)slope_hi; (void)moved; (void)conjugate; (void)stream;
	return -1;
}

#endif
