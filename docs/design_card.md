# Design card: crestml (phylo)

> Algorithmic similarity and reference-relative distinctiveness only. Scores depend on the ontology version and the named reference library; they are not percentages, not evidence of code copying or of access to source code, and an unexplained component is not evidence of novelty. draft ontology, not reviewed by a domain expert

## Resemblance (method level)

| Reference | S at method level | Share of components explained alone |
|---|---|---|
| fasttree | 0.537 | 0.595 |
| raxml-ng-fast | 0.654 | 0.607 |
| veryfasttree | 0.537 | 0.595 |
| iqtree-fast | 0.847 | 0.821 |
| veryfasttree-cuda | 0.537 | 0.595 |

iqtree-fast explains the largest share of this tool's components alone (0.821).

## Outside the library

RUS is 0.179: the slot-weighted share of this tool's components whose method no reference tool uses.

Counting the 3 unmapped items as explained gives RUS 0.156; counting them as unexplained gives 0.281.

The reference tools score 0.000 to 0.139 against each other; this tool is above that range. Leave-one-out RUS of each reference, scored against the other references: fasttree 0.000, raxml-ng-fast 0.083, veryfasttree 0.000, iqtree-fast 0.139, veryfasttree-cuda 0.000. Each reference is scored against the other 4 references and this tool against all 5, so the two numbers are not on equal terms.

By prior-art tier: published_in_field 0.179, related_in_field 0.000, textbook 0.000, none_recorded 0.000. The tier none_recorded means that the prior-art file records no earlier use; it is not evidence that none exists.

Components that no reference tool explains:

| Slot | Concept | Prior-art tier | Basis | Evidence |
|---|---|---|---|---|
| topology_search | `topology_search/stochastic_search/iterated_perturbation_search/random_nni_perturbation` | published_in_field | IQ-TREE perturbs a tree of its candidate set by 0.5(n-3) random NNIs, hill-climbs, and stops after 100 unsuccessful perturbations; its predecessor IQPNNI removed a random fraction of taxa and reinserted them by important quartet puzzling. | src/search.hpp:652-652; src/search.hpp:665-665; src/search.hpp:670-670; src/main.cpp:273-273; src/main.cpp:283-283 |
| model_selection | `model_selection/model_comparison/information_criterion_search/bic` | published_in_field | ModelFinder ranks models by AIC, AICc or BIC on a parsimony tree, and ModelTest-NG selects by AIC, BIC or decision theory. | src/likelihood.hpp:1313-1313; src/likelihood.hpp:1314-1314; src/likelihood.hpp:1370-1370; src/likelihood.hpp:1371-1371 |

## Not measured

Design choices with no ontology term. They are in neither the numerator nor the denominator of RUS:

| Slot | Description | Reason |
|---|---|---|
| distance_estimation | For ordinary-sized inputs, model-based pair likelihoods are searched on a finite distance grid with local interpolation, optional protein subsampling, curvature-based variances, and alignment-wide overlap-diversity correction. | No family/method fits the complete estimator literally: pairwise_distance requires computation from the two sequences alone, whereas model parameters and the diversity correction use the alignment; these are neither subtree profiles nor learned distances. The two-taxon special case omits the diversity correction, but uses a likelihood grid rather than the method's stated observed-difference correction. |
| distance_estimation | Large inputs invert a model-specific expected-mismatch table and divide the result by an overlap-weighted relative diversity estimated across taxa. | No family/method fits because the resulting distance depends on alignment-wide diversity and model estimates, violating the two-sequences-alone restriction of pairwise_distance; it uses neither subtree profiles nor a trained network. |
| distance_estimation | Pairs without effective overlap receive the shortest two-edge bridge through another taxon or an observed global mean fallback. | No family/method fits distance imputation through third taxa or global distances; this is not a distance computed from the two sequences alone, a profile comparison, or neural regression. |

Slots in which the mapping found no component: distance_estimation, branch_support.

This card does not measure the effect of any component on benchmark results.

## Provenance

- Extractor: gpt-6, prompt version extraction_v2, 254 anchors checked against the source.
- Mapper: gpt-6-astra, prompt version mapping_v2.
- Ontology: ontology_v1.yaml, version 1, sha256 01774f69d309.
- Reference library: phylo_sota_v1 (fasttree, raxml-ng-fast, veryfasttree, iqtree-fast, veryfasttree-cuda).
- Prior-art file: prior_art_v1.yaml, version 1, status draft.
