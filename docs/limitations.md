# Current limitations

## Data and evidence

No FUSAR-Ship imagery, trained weights, experiment predictions, or empirical findings are committed or bundled. The current local workspace has an ignored FUSAR-Ship ZIP and initial experiment artifacts; these are not part of the versioned project. The source page does not state an explicit redistribution license; review terms with the data provider before sharing the archive or derivatives.

Ingestion extracts documented category/subcategory codes and reads names from metadata paths only when mappings are unambiguous. The taxonomy inventory preserves observed codes and support counts and flags conflicting mappings. The connected split protocol isolates known pseudonymous vessel IDs, exact duplicate checksums, and manually verified links from the visual near-duplicate audit. That audit currently supports single-band 2D TIFFs and uses a difference hash to find review candidates; it is not a semantic duplicate detector and does not auto-merge candidates. It found 1,165 unreviewed candidates in the current local archive. The archive contains 5,243 valid TIFFs, all ships, and no non-ship samples; it therefore cannot support ship-versus-non-ship training or the hierarchical object's two-class head. Its counts also differ from the plan's published reference counts; see the [dataset snapshot](dataset.md#local-acquisition-snapshot-2026-12-02). The protocol cannot provide scene-held-out evaluation because verified scene IDs are not present in the available metadata. Range and azimuth pixel spacing remain unavailable until source spacing semantics are verified.

FUSAR-Ship does not establish cross-satellite generalization. AIS matchup labels may be wrong, chips may contain contextual objects, class support can be sparse, and acquisition conditions may be confounded. An unknown rejection flag indicates mismatch with known classes; it does not identify an unseen class.

## Implemented analysis boundaries

Flat and multi-head hierarchical training use separate group-disjoint validation, calibration, and test partitions. Flat open-set evaluation compares seven score methods plus support-gated OpenMax, with training-only references and validation-selected thresholds. OpenMax can be unavailable when per-class correct-training support is insufficient. Flat and hierarchical model checkpoints export to ONNX; the Rust API returns taxonomy-consistent hierarchical predictions and can deploy four flat rejection scores. The API does not decode TIFFs or preprocess images.

The built-in `sar_small_cnn`, timm architectures, and a conventional intensity/profile-feature logistic-regression baseline are available. Training supports checkpoint resume, learning-rate schedules, gradient accumulation, CUDA mixed precision, and selected training-only intensity, approximate-speckle, rotation, translation, and context-mask augmentations. These transforms require empirical validation for SAR acquisition geometry; the approximate speckle option is an ablation rather than a sensor model.

Embeddings with train-fit PCA and UMAP, exploratory t-SNE, group-disjoint prototype episodes, long-tail summaries, acquisition-condition descriptions, integrated gradients, occlusion sensitivity, Grad-CAM, Grad-CAM++, and inference-cost profiling are implemented but need a trained real-data run. No such artifacts or conclusions are bundled. CAM methods currently support convolutional feature maps; transformer token attribution remains unavailable, and Grad-CAM++ has not been validated on SAR data.

## Remaining software work

- Verified scene-held-out evaluation; the near-duplicate candidate audit is single-band and requires manual review.
- The whole-category open-set split fails on the current manifest because MMSI-derived vessel groups connect samples across all 15 observed category codes. A protocol for handling these cross-category identity/label conflicts without leaking or relabeling samples is needed.
- A model-promotion registry. The category benchmark can join matched-hardware latency profiles and report an accuracy/latency Pareto frontier, but does not designate a universally best architecture.
- Transformer token attribution. Grad-CAM++ is implemented for convolutional models but has not been validated on a real FUSAR-Ship run.
- The recognition workspace selects among configured models, compares their outputs on indexed preprocessed samples, and displays saved flat-model attribution overlays. The sample detail viewer pairs an 8-bit display derivative of the source TIFF with the normalized-intensity array; it does not expose raw TIFF bit depth or calibration metadata. TIFF uploads and hierarchical-model attribution overlays remain unavailable. Similar-sample retrieval compares normalized learned embeddings using cosine similarity and excludes samples assigned to the same vessel group; it does not establish vessel identity or physical similarity.
- Full route-by-route responsive inspection and an automated container integration test.

The platform is intended for historical scientific research. It is not an operational maritime tracking or targeting system.
