//! Tokenisation by byte-pair encoding (BPE), and comparing embeddings.
//!
//! BPE starts from single characters and repeatedly merges the most
//! frequent adjacent pair into a new token, so common words become one
//! token while rare words are spelled from pieces and nothing is ever
//! "out of vocabulary".

use std::collections::BTreeMap;

/// Learn up to `merges` merges from a corpus of words. Returns the merges in
/// the order they were learned. Ties go to the alphabetically first pair, so
/// the result is deterministic.
pub fn learn_bpe(words: &[&str], merges: usize) -> Vec<(String, String)> {
    let mut corpus: Vec<Vec<String>> = words.iter().map(|w| w.chars().map(String::from).collect()).collect();
    let mut learned = Vec::new();
    for _ in 0..merges {
        let mut counts: BTreeMap<(String, String), usize> = BTreeMap::new();
        for word in &corpus {
            for pair in word.windows(2) {
                *counts.entry((pair[0].clone(), pair[1].clone())).or_default() += 1;
            }
        }
        let Some((pair, count)) = counts.into_iter().max_by(|a, b| a.1.cmp(&b.1).then(b.0.cmp(&a.0))) else { break };
        if count < 2 {
            break;
        }
        for word in &mut corpus {
            *word = merge(word, &pair);
        }
        learned.push(pair);
    }
    learned
}

fn merge(word: &[String], pair: &(String, String)) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < word.len() {
        if i + 1 < word.len() && word[i] == pair.0 && word[i + 1] == pair.1 {
            out.push(format!("{}{}", pair.0, pair.1));
            i += 2;
        } else {
            out.push(word[i].clone());
            i += 1;
        }
    }
    out
}

/// Split a word into tokens by applying the learned merges in order.
pub fn encode(word: &str, merges: &[(String, String)]) -> Vec<String> {
    let mut tokens: Vec<String> = word.chars().map(String::from).collect();
    for m in merges {
        tokens = merge(&tokens, m);
    }
    tokens
}

/// Cosine similarity of two embedding vectors.
pub fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let norm = |v: &[f64]| v.iter().map(|x| x * x).sum::<f64>().sqrt();
    let n = norm(a) * norm(b);
    if n == 0.0 { 0.0 } else { dot / n }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frequent_pairs_merge_first() {
        let corpus = ["low", "low", "low", "lower", "lowest", "newest", "newest", "widest"];
        let merges = learn_bpe(&corpus, 4);
        assert_eq!(merges[0], ("l".to_string(), "o".to_string()), "l-o appears 5 times");
        assert_eq!(merges[1], ("lo".to_string(), "w".to_string()));
        // e-s and s-t both appear 4 times; the tie goes to e-s, and then es-t
        assert_eq!(merges[2], ("e".to_string(), "s".to_string()));
        assert_eq!(merges[3], ("es".to_string(), "t".to_string()));
        assert_eq!(encode("low", &merges), vec!["low"]);
        assert_eq!(encode("lowest", &merges), vec!["low", "est"]);
        assert_eq!(encode("newest", &merges), vec!["n", "e", "w", "est"]);
        // a word never seen still encodes, from smaller pieces
        let unseen = encode("slowly", &merges);
        assert_eq!(unseen.concat(), "slowly");
        assert!(unseen.contains(&"low".to_string()));
    }

    #[test]
    fn learning_stops_when_nothing_repeats() {
        assert!(learn_bpe(&["abc", "def"], 10).is_empty());
        assert!(learn_bpe(&[], 3).is_empty());
    }

    #[test]
    fn cosine_similarity_of_embeddings() {
        assert!((cosine(&[1.0, 0.0], &[2.0, 0.0]) - 1.0).abs() < 1e-12);
        assert!(cosine(&[1.0, 0.0], &[0.0, 3.0]).abs() < 1e-12);
        assert!((cosine(&[1.0, 2.0], &[-1.0, -2.0]) + 1.0).abs() < 1e-12);
        assert_eq!(cosine(&[0.0, 0.0], &[1.0, 1.0]), 0.0);
        // king - man + woman lands nearest queen in this toy embedding
        let (king, man, woman, queen) = ([0.9, 0.8, 0.1], [0.5, 0.1, 0.1], [0.5, 0.1, 0.9], [0.9, 0.8, 0.9]);
        let target: Vec<f64> = (0..3).map(|i| king[i] - man[i] + woman[i]).collect();
        assert!(cosine(&target, &queen) > cosine(&target, &king));
    }
}
