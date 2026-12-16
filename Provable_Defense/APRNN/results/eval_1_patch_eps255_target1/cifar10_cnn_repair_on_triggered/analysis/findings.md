- **Baseline:** clean accuracy 76.02%, ASR 100.00%.

- **Highest observed clean accuracy:** n=1, k=9, B=3; clean accuracy **76.38%**, ASR **69.17%**, delta L2 **6.385**. The clean-accuracy change is +0.36 pp.

- **Lowest observed ASR:** n=1000, k=9, B=3; ASR **21.48%**, clean accuracy **32.30%**, delta L2 **111.493**. The clean drawdown is 43.72 pp.

- **Matched layer comparison, n=1, B=3:** switching k=7 → k=9 changes clean accuracy by +4.76 pp and ASR by -28.98 pp; delta L2 changes from 11.836 to 6.385.

- **Matched layer comparison, n=1, B=1000:** switching k=7 → k=9 changes clean accuracy by +1.45 pp and ASR by -16.51 pp; delta L2 changes from 22.318 to 9.744.

- **Matched layer comparison, n=50, B=3:** switching k=7 → k=9 changes clean accuracy by +2.98 pp and ASR by -10.45 pp; delta L2 changes from 98.436 to 74.051.

- **Matched layer comparison, n=50, B=1000:** switching k=7 → k=9 changes clean accuracy by +2.00 pp and ASR by +2.39 pp; delta L2 changes from 210.731 to 106.125.

- **Matched layer comparison, n=1000, B=3:** switching k=7 → k=9 changes clean accuracy by -20.61 pp and ASR by -28.42 pp; delta L2 changes from 291.775 to 111.493.

- **Matched bound comparison, n=1, k=7:** increasing B=3 → 1000 changes clean accuracy by +2.94 pp and ASR by -13.98 pp; delta L2 changes from 11.836 to 22.318.

- **Matched bound comparison, n=1, k=9:** increasing B=3 → 1000 changes clean accuracy by -0.37 pp and ASR by -1.51 pp; delta L2 changes from 6.385 to 9.744.

- **Matched bound comparison, n=10, k=9:** increasing B=3 → 6 changes clean accuracy by +6.10 pp and ASR by +4.77 pp; delta L2 changes from 36.819 to 44.316.

- **Matched bound comparison, n=10, k=9:** increasing B=6 → 1000 changes clean accuracy by -2.68 pp and ASR by -5.29 pp; delta L2 changes from 44.316 to 65.620.

- **Matched bound comparison, n=25, k=7:** increasing B=3 → 1000 changes clean accuracy by -5.02 pp and ASR by -12.96 pp; delta L2 changes from 75.892 to 165.224.

- **Matched bound comparison, n=50, k=7:** increasing B=3 → 1000 changes clean accuracy by -5.49 pp and ASR by -3.11 pp; delta L2 changes from 98.436 to 210.731.

- **Matched bound comparison, n=50, k=9:** increasing B=3 → 1000 changes clean accuracy by -6.47 pp and ASR by +9.73 pp; delta L2 changes from 74.051 to 106.125.

- **Matched bound comparison, n=500, k=9:** increasing B=3 → 1000 changes clean accuracy by -4.68 pp and ASR by +9.59 pp; delta L2 changes from 120.942 to 374.449.

- **Interpretation:** assess clean accuracy, ASR, and triggered accuracy together. Satisfying the repair points and reducing ASR do not by themselves establish a useful repair.
