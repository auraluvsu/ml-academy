//! 2-D convolution and max pooling, the building blocks of a CNN.
//!
//! A small kernel slides across the image; at each position the output is
//! the sum of the kernel's weights times the pixels under it. The same few
//! weights are reused everywhere, so a feature detector (an edge, a corner)
//! is learned once and found anywhere in the image. (Strictly this is
//! cross-correlation, as in every deep-learning library.)

/// A grayscale image or feature map, row by row.
pub type Image = Vec<Vec<f64>>;

/// Zero padding of `p` pixels on every side.
pub fn pad(img: &Image, p: usize) -> Image {
    let (h, w) = (img.len(), img.first().map_or(0, Vec::len));
    let mut out = vec![vec![0.0; w + 2 * p]; h + 2 * p];
    for (r, row) in img.iter().enumerate() {
        out[r + p][p..p + w].copy_from_slice(row);
    }
    out
}

/// The output size of a convolution along one dimension:
/// floor((n + 2p - k) / s) + 1.
pub fn output_size(n: usize, k: usize, pad: usize, stride: usize) -> usize {
    (n + 2 * pad).checked_sub(k).map_or(0, |d| d / stride.max(1) + 1)
}

/// Convolve `img` with `kernel` ("valid": no padding) at the given stride.
pub fn conv2d(img: &Image, kernel: &Image, stride: usize) -> Image {
    let (h, w) = (img.len(), img.first().map_or(0, Vec::len));
    let (kh, kw) = (kernel.len(), kernel.first().map_or(0, Vec::len));
    let (oh, ow) = (output_size(h, kh, 0, stride), output_size(w, kw, 0, stride));
    (0..oh)
        .map(|i| {
            (0..ow)
                .map(|j| {
                    let mut s = 0.0;
                    for a in 0..kh {
                        for b in 0..kw {
                            s += kernel[a][b] * img[i * stride + a][j * stride + b];
                        }
                    }
                    s
                })
                .collect()
        })
        .collect()
}

/// Gradients of a stride-1 convolution: given dL/d(output), return
/// (dL/d(kernel), dL/d(image)).
pub fn conv2d_backward(img: &Image, kernel: &Image, d_out: &Image) -> (Image, Image) {
    let (kh, kw) = (kernel.len(), kernel[0].len());
    let mut dk = vec![vec![0.0; kw]; kh];
    let mut dimg = vec![vec![0.0; img[0].len()]; img.len()];
    for (i, row) in d_out.iter().enumerate() {
        for (j, g) in row.iter().enumerate() {
            for a in 0..kh {
                for b in 0..kw {
                    dk[a][b] += g * img[i + a][j + b];
                    dimg[i + a][j + b] += g * kernel[a][b];
                }
            }
        }
    }
    (dk, dimg)
}

/// Max pooling over non-overlapping `size` x `size` windows.
pub fn max_pool(img: &Image, size: usize) -> Image {
    let size = size.max(1);
    let (h, w) = (img.len() / size, img.first().map_or(0, Vec::len) / size);
    (0..h)
        .map(|i| {
            (0..w)
                .map(|j| {
                    (0..size)
                        .flat_map(|a| (0..size).map(move |b| (a, b)))
                        .map(|(a, b)| img[i * size + a][j * size + b])
                        .fold(f64::NEG_INFINITY, f64::max)
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(rows: &[&[f64]]) -> Image {
        rows.iter().map(|r| r.to_vec()).collect()
    }

    #[test]
    fn a_vertical_edge_detector_finds_the_edge() {
        // dark on the left, bright on the right
        let img = image(&[&[0.0, 0.0, 1.0, 1.0], &[0.0, 0.0, 1.0, 1.0], &[0.0, 0.0, 1.0, 1.0], &[0.0, 0.0, 1.0, 1.0]]);
        let edge = image(&[&[-1.0, 0.0, 1.0], &[-1.0, 0.0, 1.0], &[-1.0, 0.0, 1.0]]);
        assert_eq!(conv2d(&img, &edge, 1), image(&[&[3.0, 3.0], &[3.0, 3.0]]));
        let flat = vec![vec![5.0; 4]; 4];
        assert_eq!(conv2d(&flat, &edge, 1), image(&[&[0.0, 0.0], &[0.0, 0.0]]), "no edge, no response");
    }

    #[test]
    fn output_sizes_follow_the_formula() {
        assert_eq!(output_size(28, 3, 0, 1), 26);
        assert_eq!(output_size(28, 3, 1, 1), 28, "'same' padding keeps the size");
        assert_eq!(output_size(32, 5, 0, 1), 28);
        assert_eq!(output_size(7, 3, 0, 2), 3);
        assert_eq!(output_size(2, 3, 0, 1), 0);
        let img = vec![vec![1.0; 5]; 5];
        assert_eq!(conv2d(&pad(&img, 1), &vec![vec![1.0; 3]; 3], 1).len(), 5);
        assert_eq!(conv2d(&img, &vec![vec![1.0; 3]; 3], 2), image(&[&[9.0, 9.0], &[9.0, 9.0]]));
    }

    #[test]
    fn convolution_gradients_match_numerical_differentiation() {
        let img = image(&[&[0.2, -0.5, 1.0, 0.3], &[0.7, 0.1, -0.4, 0.9], &[-0.6, 0.8, 0.5, -0.2], &[0.4, -0.3, 0.6, 0.0]]);
        let kernel = image(&[&[0.3, -0.7], &[0.5, 0.2]]);
        let weights = image(&[&[1.0, -2.0, 0.5], &[0.3, 1.5, -1.0], &[2.0, 0.1, -0.4]]); // L = sum of weights * out
        let loss = |img: &Image, k: &Image| {
            conv2d(img, k, 1).iter().zip(&weights).map(|(r, w)| r.iter().zip(w).map(|(a, b)| a * b).sum::<f64>()).sum::<f64>()
        };
        let (dk, dimg) = conv2d_backward(&img, &kernel, &weights);
        let h = 1e-6;
        for a in 0..2 {
            for b in 0..2 {
                let (mut up, mut down) = (kernel.clone(), kernel.clone());
                up[a][b] += h;
                down[a][b] -= h;
                assert!(((loss(&img, &up) - loss(&img, &down)) / (2.0 * h) - dk[a][b]).abs() < 1e-6);
            }
        }
        for r in 0..4 {
            for c in 0..4 {
                let (mut up, mut down) = (img.clone(), img.clone());
                up[r][c] += h;
                down[r][c] -= h;
                assert!(((loss(&up, &kernel) - loss(&down, &kernel)) / (2.0 * h) - dimg[r][c]).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn max_pooling_keeps_the_strongest_response() {
        let img = image(&[&[1.0, 3.0, 0.0, 2.0], &[4.0, 2.0, 1.0, 1.0], &[0.0, 1.0, 5.0, 6.0], &[2.0, 0.0, 7.0, 0.0]]);
        assert_eq!(max_pool(&img, 2), image(&[&[4.0, 2.0], &[2.0, 7.0]]));
    }
}
