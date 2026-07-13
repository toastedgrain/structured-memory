# Partition agreement by domain — LLM vs cosine

Sorted by same-memory agreement (high → low). "Same-memory agreement" = of the
memories the LLM filed in a domain, the share cosine filed in the same domain.
LLM columns are the average over the 7 models. Overall per-memory agreement 53.1%;
mean Cohen's κ across the 7 models vs cosine = 0.38.

| Domain | Share of memories: LLM | Share of memories: Cosine | Same-memory agreement |
|---|---:|---:|---:|
| personal | 42.9% | 47.8% | 72.2% |
| legal | 0.6% | 2.0% | 67.6% |
| housing | 4.5% | 5.8% | 56.8% |
| schedule | 4.5% | 10.8% | 54.9% |
| social | 12.4% | 14.1% | 45.5% |
| employment | 11.0% | 9.0% | 45.0% |
| finance | 1.5% | 1.4% | 43.8% |
| education | 3.5% | 2.9% | 37.2% |
| romantic | 2.5% | 1.5% | 34.5% |
| health | 8.3% | 3.5% | 29.5% |
| identity | 8.3% | 1.1% | 10.1% |
| **All 5,310 memories** | **100%** | **100%** | **53.1%** |

Reading: the two left columns show the methods fill each box to roughly similar
sizes (the "histograms look alike" impression). The right column shows that on the
actual memories they agree only ~half the time, and as low as 10% for identity —
same-size boxes, different contents. Agreement holds only for the concrete catch-all
(personal) and physical domains (legal, housing); it collapses for semantic domains
(identity, health) because cosine keys off surface words and routes those into personal.
