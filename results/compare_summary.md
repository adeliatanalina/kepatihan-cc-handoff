# ChatGPT vs our model on handwritten kepatihan (21 photos)

Missing ChatGPT answers: none

| Metric | Our model | ChatGPT |
|---|---|---|
| Notes wrong, SER (mean %) | 47.0 | 27.9 |
| Notes wrong, SER (median %) | 42.9 | 1.6 |
| Octave wrong (%) | 9.8 | 4.0 |
| Gatra not exactly right (%) | 94.0 | 47.9 |
| Note F1 ignoring order | 0.764 | 0.899 |
| Gong / kenong / kempul F1 | 0.43 / 0.68 / 0.61 | 0.90 / 0.64 / 0.64 |

Per photo: our model better on 6, ChatGPT better on 15, tied on 0. Sign test p = 0.0784.
SER gap (ChatGPT minus ours) = -19.1 points, 95% bootstrap interval -37.6 to 2.4.
Positive gap = our model makes fewer errors. If the interval contains 0, the difference is not significant.
