# Image resampling and evaluation

Resample images using known transformations or estimate spatial alignment. Evaluate reconstruction errors against a reference image.

## Registration and resampling

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.reslice` | Resample an image onto another prescription's grid using header geometry |
| {obj}`~bartorch.tools.affine_transform` | Resample an image using an affine transformation |
| {obj}`~bartorch.tools.warp` | Resample an image using a displacement field |
| {obj}`~bartorch.tools.register_affine` | Estimate affine alignment using mutual information |
| {obj}`~bartorch.tools.register_nonrigid` | Estimate nonrigid alignment using greedy SyN or TV-L1 optical flow |
| {obj}`~bartorch.tools.estimate_shift` | Estimate subvoxel translation from the cross-spectrum |

## Image and ROI metrics

| Object | Description |
| --- | --- |
| {obj}`~bartorch.tools.nrmse` | Normalized root-mean-square error, optionally after least-squares intensity scaling |
| {obj}`~bartorch.tools.mse` | Mean squared error |
| {obj}`~bartorch.tools.psnr` | Peak signal-to-noise ratio of image magnitudes |
| {obj}`~bartorch.tools.ssim` | Structural similarity of image magnitudes |
| {obj}`~bartorch.tools.roi_stat` | Calculate a statistic within a region of interest |
