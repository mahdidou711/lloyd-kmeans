"""Color quantization of a uint8 RGB image with Lloyd's algorithm."""

import numpy as np

from lloyd_kmeans.kmeans import kmeans


def _rgb_centers(centers):
    centers = np.asarray(centers)
    if (centers.ndim != 2 or centers.shape[1] != 3 or len(centers) == 0
            or centers.dtype.kind not in "biuf" or not np.isfinite(centers).all()
            or np.any(centers < 0) or np.any(centers > 255)):
        raise ValueError("centers must be a finite RGB matrix (K, 3) within [0, 255].")
    return centers


def image_to_pixels(image):
    """Copy a uint8 image (H, W, 3) into a float64 matrix (H*W, 3) in C order.

    Pixel (i, j) becomes row i*W+j. Intensities stay within [0, 255], with no
    normalization, gamma correction, spatial coordinates or subsampling.
    Grayscale, RGBA, uint16 and floating-point images are rejected to avoid any
    implicit interpretation of their scale. Non-contiguous views are accepted.
    """
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
        raise ValueError("image must have the non-empty shape (H, W, 3).")
    if image.dtype != np.uint8:
        raise ValueError("image must be of type uint8, with RGB channels within [0, 255].")
    return image.reshape(-1, 3, order="C").astype(np.float64)


def reconstruct_image(labels, centers, image_shape):
    """Rebuild an (H, W, 3) image from C-order labels and RGB centers.

    Each prototype channel is rounded to nearest with np.rint (half-integers to
    the even integer), then converted to uint8. There is no new assignment after
    this rounding: each pixel keeps its cluster label. At most K colors are
    present, fewer if groups are empty or rounded colors coincide. The inertia
    of kmeans refers to the floating-point centers, not to this whole image.
    """
    if (len(image_shape) != 3 or image_shape[2] != 3
            or any(not isinstance(n, (int, np.integer))
                   or isinstance(n, (bool, np.bool_)) or n < 1 for n in image_shape)):
        raise ValueError("image_shape must be a non-empty shape (H, W, 3).")
    centers = _rgb_centers(centers)
    labels = np.asarray(labels)
    if (labels.shape != (image_shape[0] * image_shape[1],)
            or labels.dtype.kind not in "iu" or np.any(labels < 0)
            or np.any(labels >= len(centers))):
        raise ValueError("labels must contain H*W integer indices between 0 and K-1.")
    palette = np.rint(centers).astype(np.uint8)
    return palette[labels].reshape(tuple(image_shape), order="C")


def segment_image(image, K, *, init=None, rng=None, max_iter=300):
    """Return (segmented uint8 image, KMeansResult), without modifying the inputs.

    K, rng and max_iter follow the contract of kmeans exactly. init must in
    addition contain RGB colors within [0, 255], including for empty groups.
    This constraint is checked before running Lloyd's algorithm. A result that
    did not converge remains available and must be identified as such by the
    caller. All pixels, repeated colors included, take part in the computation.
    """
    pixels = image_to_pixels(image)
    if init is not None:
        init = _rgb_centers(init)
    result = kmeans(pixels, K, init=init, rng=rng, max_iter=max_iter)
    segmented = reconstruct_image(result.labels, result.centers, np.shape(image))
    return segmented, result
