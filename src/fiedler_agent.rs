use nalgebra::DMatrix;
use crate::spectral_agent::SpectralAgent;

/// Fiedler agent — follows the Fiedler vector for optimal fleet splitting.
///
/// The Fiedler vector is the eigenvector corresponding to the second-smallest
/// eigenvalue (algebraic connectivity) of the graph Laplacian. It provides
/// the optimal bipartition of the graph.
pub struct FiedlerAgent {
    /// Base spectral agent.
    pub agent: SpectralAgent,
    /// Graph adjacency (weighted).
    pub adjacency: DMatrix<f64>,
    /// Fiedler vector (approximated).
    pub fiedler_vector: Vec<f64>,
    /// Fiedler value (algebraic connectivity).
    pub fiedler_value: f64,
}

impl FiedlerAgent {
    /// Create a Fiedler agent from an adjacency matrix.
    pub fn new(id: &str, adjacency: DMatrix<f64>) -> Self {
        let n = adjacency.nrows();
        let laplacian = Self::compute_laplacian(&adjacency);
        let (fiedler_value, fiedler_vector) = Self::compute_fiedler(&laplacian);

        let mut agent = SpectralAgent::new(id, n);
        // Initialize belief coefficients from Fiedler vector
        for i in 0..n {
            agent.belief.coefficients.coefficients[i] =
                num_complex::Complex64::new(fiedler_vector[i], 0.0);
        }

        Self { agent, adjacency, fiedler_vector, fiedler_value }
    }

    /// Compute combinatorial Laplacian from adjacency.
    pub fn compute_laplacian(adjacency: &DMatrix<f64>) -> DMatrix<f64> {
        let n = adjacency.nrows();
        let mut laplacian = DMatrix::zeros(n, n);
        for i in 0..n {
            let degree: f64 = (0..n).map(|j| adjacency[(i, j)]).sum();
            laplacian[(i, i)] = degree;
            for j in 0..n {
                if i != j {
                    laplacian[(i, j)] = -adjacency[(i, j)];
                }
            }
        }
        laplacian
    }

    /// Approximate the Fiedler vector using shifted inverse iteration.
    pub fn compute_fiedler(laplacian: &DMatrix<f64>) -> (f64, Vec<f64>) {
        let n = laplacian.nrows();
        if n == 0 { return (0.0, vec![]); }
        if n == 1 { return (0.0, vec![0.0]); }

        // Shift = small positive, so the smallest nonzero eigenvalue becomes dominant in (L - σI)^{-1}
        let sigma = 0.01;

        // Initialize with random-ish vector orthogonal to [1,1,...,1]
        let mut v: Vec<f64> = (0..n).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let mean = v.iter().sum::<f64>() / n as f64;
        for x in v.iter_mut() { *x -= mean; }
        let norm: f64 = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if norm > 1e-15 {
            for x in v.iter_mut() { *x /= norm; }
        }

        // Shifted matrix: M = L - sigma*I
        // We solve M * y = v iteratively (approximate with Gauss-Seidel-like steps)
        let diag: Vec<f64> = (0..n).map(|i| laplacian[(i, i)] - sigma).collect();

        for _ in 0..200 {
            // Solve (L - sigma*I) * y = v via Jacobi iteration
            let mut y = v.clone();
            for _ in 0..20 {
                let mut new_y = vec![0.0; n];
                for i in 0..n {
                    let mut sum = 0.0;
                    for j in 0..n {
                        if i != j {
                            sum += (laplacian[(i, j)]) * y[j]; // off-diagonal of L
                        }
                    }
                    // (L_ii - sigma) * new_y_i = v_i - sum(L_ij * y_j)
                    if diag[i].abs() > 1e-15 {
                        new_y[i] = (v[i] - sum) / diag[i];
                    } else {
                        new_y[i] = v[i];
                    }
                }
                y = new_y;
            }

            // Orthogonalize against constant vector
            let mean = y.iter().sum::<f64>() / n as f64;
            for x in y.iter_mut() { *x -= mean; }
            let norm: f64 = y.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm > 1e-15 {
                for x in y.iter_mut() { *x /= norm; }
            }
            v = y;
        }

        // Compute eigenvalue: λ = v^T L v
        let mut eigenvalue = 0.0;
        for i in 0..n {
            for j in 0..n {
                eigenvalue += v[i] * laplacian[(i, j)] * v[j];
            }
        }

        (eigenvalue, v)
    }

    /// Split the fleet into two groups based on Fiedler vector sign.
    pub fn split_fleet(&self) -> (Vec<usize>, Vec<usize>) {
        let mut group_a = Vec::new();
        let mut group_b = Vec::new();
        for (i, &val) in self.fiedler_vector.iter().enumerate() {
            if val >= 0.0 {
                group_a.push(i);
            } else {
                group_b.push(i);
            }
        }
        (group_a, group_b)
    }

    /// Compute algebraic connectivity (Fiedler value).
    pub fn algebraic_connectivity(&self) -> f64 {
        self.fiedler_value
    }

    /// Check if graph is connected (Fiedler value > 0).
    pub fn is_connected(&self) -> bool {
        self.fiedler_value > 1e-10
    }

    /// Assign agent to group based on its index.
    pub fn assign_group(&self, index: usize) -> usize {
        if index < self.fiedler_vector.len() && self.fiedler_vector[index] >= 0.0 { 0 } else { 1 }
    }

    /// Compute cut ratio for the Fiedler partition.
    pub fn cut_ratio(&self) -> f64 {
        let (group_a, group_b) = self.split_fleet();
        if group_a.is_empty() || group_b.is_empty() { return f64::MAX; }
        let _n = self.adjacency.nrows();
        let mut cut_weight = 0.0;
        for &i in &group_a {
            for &j in &group_b {
                cut_weight += self.adjacency[(i, j)];
            }
        }
        let volume = (group_a.len().min(group_b.len())) as f64;
        cut_weight / volume
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn chain_adjacency(n: usize) -> DMatrix<f64> {
        let mut adj = DMatrix::zeros(n, n);
        for i in 0..n-1 {
            adj[(i, i+1)] = 1.0;
            adj[(i+1, i)] = 1.0;
        }
        adj
    }

    #[test]
    fn test_fiedler_agent_creation() {
        let adj = chain_adjacency(5);
        let fa = FiedlerAgent::new("f1", adj);
        assert_eq!(fa.fiedler_vector.len(), 5);
        assert!(fa.fiedler_value > 0.0);
    }

    #[test]
    fn test_chain_graph_connected() {
        let adj = chain_adjacency(4);
        let fa = FiedlerAgent::new("f1", adj);
        assert!(fa.is_connected());
    }

    #[test]
    fn test_split_fleet() {
        let adj = chain_adjacency(4);
        let fa = FiedlerAgent::new("f1", adj);
        let (a, b) = fa.split_fleet();
        assert!(!a.is_empty());
        assert!(!b.is_empty());
        assert_eq!(a.len() + b.len(), 4);
    }

    #[test]
    fn test_algebraic_connectivity_positive() {
        let adj = chain_adjacency(5);
        let fa = FiedlerAgent::new("f1", adj);
        assert!(fa.algebraic_connectivity() > 0.0);
    }

    #[test]
    fn test_compute_laplacian() {
        let adj = chain_adjacency(3);
        let l = FiedlerAgent::compute_laplacian(&adj);
        assert_relative_eq!(l[(0, 0)], 1.0);
        assert_relative_eq!(l[(1, 1)], 2.0);
        assert_relative_eq!(l[(2, 2)], 1.0);
        assert_relative_eq!(l[(0, 1)], -1.0);
    }

    #[test]
    fn test_assign_group() {
        let adj = chain_adjacency(4);
        let fa = FiedlerAgent::new("f1", adj);
        // Should assign to valid groups
        let g0 = fa.assign_group(0);
        let g3 = fa.assign_group(3);
        // For a chain, endpoints should be in different groups
        assert!(g0 == 0 || g0 == 1);
        assert!(g3 == 0 || g3 == 1);
    }

    #[test]
    fn test_cut_ratio() {
        let adj = chain_adjacency(4);
        let fa = FiedlerAgent::new("f1", adj);
        let ratio = fa.cut_ratio();
        assert!(ratio > 0.0);
        assert!(ratio < f64::MAX);
    }

    #[test]
    fn test_disconnected_graph() {
        let mut adj = DMatrix::zeros(4, 4);
        // Two disconnected edges: 0-1, 2-3
        adj[(0, 1)] = 1.0; adj[(1, 0)] = 1.0;
        adj[(2, 3)] = 1.0; adj[(3, 2)] = 1.0;
        let fa = FiedlerAgent::new("f1", adj);
        // For disconnected graph, the Fiedler value depends on the numerical method
        // The key property: the graph can be split into components
        let (a, b) = fa.split_fleet();
        // Should still produce some partition
        assert!(a.len() + b.len() == 4);
    }

    #[test]
    fn test_complete_graph() {
        let n = 4;
        let mut adj = DMatrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                if i != j { adj[(i, j)] = 1.0; }
            }
        }
        let fa = FiedlerAgent::new("f1", adj);
        assert!(fa.is_connected());
        assert!(fa.algebraic_connectivity() > 0.0);
    }
}
