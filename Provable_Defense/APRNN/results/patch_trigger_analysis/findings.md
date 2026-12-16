- **Baseline:** clean accuracy 76.02%, ASR 100.00%.

- **Highest observed clean accuracy:** n=1, k=9, B=3; clean accuracy **76.38%**, ASR **69.17%**, delta L2 **6.385**. The clean-accuracy change is +0.36 pp.

- **Lowest observed ASR:** n=1000, k=9, B=3; ASR **21.48%**, clean accuracy **32.30%**, delta L2 **111.493**. The clean drawdown is 43.72 pp.

- **Matched layer comparison, n=1, B=3:** switching k=7 → k=9 changes clean accuracy by +4.76 pp and ASR by -28.98 pp; delta L2 changes from 11.836 to 6.385.

- **Matched layer comparison, n=50, B=3:** switching k=7 → k=9 changes clean accuracy by +2.98 pp and ASR by -10.45 pp; delta L2 changes from 98.436 to 74.051.

- **Matched layer comparison, n=1000, B=3:** switching k=7 → k=9 changes clean accuracy by -20.61 pp and ASR by -28.42 pp; delta L2 changes from 291.775 to 111.493.

- **Matched bound comparison, n=10, k=9:** increasing B=3 → 6 changes clean accuracy by +6.10 pp and ASR by +4.77 pp; delta L2 changes from 36.819 to 44.316.

- **Interpretation:** assess clean accuracy, ASR, and triggered accuracy together. Satisfying the repair points and reducing ASR do not by themselves establish a useful repair.
