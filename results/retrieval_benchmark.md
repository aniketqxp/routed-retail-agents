# Retrieval benchmark

Generated 2026-11-18T20:52:05+00:00. 40 labelled queries over 42 policy chunks, top 4, embedding model `sentence-transformers/all-MiniLM-L6-v2`, 5 timed runs per query and mode.

| Metric | vector (alpha 1.0) | hybrid (alpha 0.5) | bm25 (alpha 0.0) |
| --- | ---: | ---: | ---: |
| Hit@1 | 0.825 | 0.700 | 0.675 |
| Recall@4 | 0.950 | 0.900 | 0.725 |
| MRR@4 | 0.875 | 0.769 | 0.696 |
| p50 latency (ms) | 63.4 | 63.3 | 63.4 |
| p95 latency (ms) | 68.8 | 68.6 | 69.9 |

## keyword queries (20)

| Metric | vector | hybrid | bm25 |
| --- | ---: | ---: | ---: |
| Hit@1 | 0.950 | 1.000 | 1.000 |
| Recall | 1.000 | 1.000 | 1.000 |
| MRR | 0.975 | 1.000 | 1.000 |

## paraphrase queries (20)

| Metric | vector | hybrid | bm25 |
| --- | ---: | ---: | ---: |
| Hit@1 | 0.700 | 0.400 | 0.350 |
| Recall | 0.900 | 0.800 | 0.450 |
| MRR | 0.775 | 0.537 | 0.392 |

## Queries without a relevant top hit

- vector K03: top hit pricing-and-price-match.md / Manager discretionary discounts
- vector P02: top hit inventory-and-replenishment.md / Emergency replenishment
- vector P08: top hit returns-and-refunds.md / Apparel and footwear
- vector P10: top hit supplier-delay-response.md / Store notification
- vector P13: top hit data-privacy-and-customer-information.md / Privacy incidents
- vector P16: top hit inventory-and-replenishment.md / Cycle counts
- vector P19: top hit shipping-and-order-fulfillment.md / Damaged or lost shipments
- hybrid P02: top hit supplier-delay-response.md / Ownership
- hybrid P03: top hit warranty-and-repairs.md / In-store exchange for defects
- hybrid P05: top hit pricing-and-price-match.md / Markdown schedule
- hybrid P06: top hit inventory-and-replenishment.md / Cycle counts
- hybrid P07: top hit pricing-and-price-match.md / Price match
- hybrid P08: top hit returns-and-refunds.md / Standard return window
- hybrid P10: top hit shipping-and-order-fulfillment.md / Damaged or lost shipments
- hybrid P12: top hit store-operations.md / Opening checklist
- hybrid P14: top hit pricing-and-price-match.md / Manager discretionary discounts
- hybrid P15: top hit health-safety-and-recalls.md / Product recalls
- hybrid P16: top hit health-safety-and-recalls.md / Customer refunds for recalled products
- hybrid P20: top hit shipping-and-order-fulfillment.md / Damaged or lost shipments
- bm25 P02: top hit supplier-delay-response.md / Ownership
- bm25 P03: top hit warranty-and-repairs.md / In-store exchange for defects
- bm25 P05: top hit pricing-and-price-match.md / Markdown schedule
- bm25 P06: top hit inventory-and-replenishment.md / Cycle counts
- bm25 P07: top hit pricing-and-price-match.md / Price match
- bm25 P08: top hit returns-and-refunds.md / Standard return window
- bm25 P10: top hit shipping-and-order-fulfillment.md / Damaged or lost shipments
- bm25 P11: top hit pricing-and-price-match.md / Price match
- bm25 P12: top hit store-operations.md / Opening checklist
- bm25 P14: top hit pricing-and-price-match.md / Manager discretionary discounts
- bm25 P15: top hit health-safety-and-recalls.md / Product recalls
- bm25 P16: top hit data-privacy-and-customer-information.md / Privacy incidents
- bm25 P20: top hit shipping-and-order-fulfillment.md / Damaged or lost shipments

Latency is wall time for `PolicyIndex.search` from the host: query embedding on CPU
plus one Weaviate hybrid query over gRPC. All modes embed the query.
