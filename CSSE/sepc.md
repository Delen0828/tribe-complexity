# Python package specification for stimulus encoding and decoding

**Product.** A researcher supplies a dataset of stimuli. For each stimulus the package runs pretrained TRIBE v2, saves its predicted fMRI time series, and passes the saved signal to an independently pretrained decoder. The researcher receives both the simulated response and a decoded result tied to the same stimulus ID. The scientific question is which distinctions between stimuli survive both models. A decoded result characterizes the model pipeline. Establishing correspondence with human brain activity requires a separate comparison with measured fMRI.

## First experiment

A perception researcher supplies a folder of pictures of faces and places. The package simulates a cortical response for each picture and returns a ranked vocabulary of terms associated with each response. The researcher can ask whether a prespecified face-related term ranks higher for faces than for places, and inspect the failures. For a decoder trained to retrieve pictures, the analogous experiment asks where the source image ranks in a fixed gallery of alternatives. Presenting a stimulus to TRIBE requires its media file. Decoding that response must also work in a fresh process with the source media and answer key unavailable.

| Stage | Deliverable |
|---|---|
| Existing foundation | The repository prepares still images as three-second silent clips, runs pretrained TRIBE v2, saves three 1 Hz predictions over 20,484 cortical vertices, and validates completed runs. The existing viewer is one consumer of these arrays. [Current protocol](../tribe/README.md) |
| Intended submission prototype | An installable Python package accepts an unfamiliar image dataset, performs real pretrained inference in both directions, and writes a per-stimulus response and ranked words. The first candidate produces neuroscience vocabulary terms. An actual run with pinned model assets and a shareable example is the acceptance test. |
| Fellowship release | Support short video, audio and text through explicit encoding protocols. Ship the tested word decoder and evaluate an image-retrieval adapter on a fixed gallery. Publish which input types, windows and decoders passed validation. Image reconstruction is a further extension for a compatible generative checkpoint. |

## User workflow and data contract

The proposed Python API below illustrates the two independently callable stages. Names are provisional. The package should run locally without starting the viewer.

```python
from stimulus_brain import simulate, decode

responses = simulate("study/stimuli.csv", encoder="tribev2", output_dir="run/responses")
terms = decode(responses, decoder="gclda-terms", output_dir="run/terms")
```

1. **Load the dataset.** The CSV requires a unique opaque stimulus ID, a modality and a media path relative to the manifest. For example, `s001,image,media/face01.png`. A clip may specify start and stop times in seconds. Each row starts an independent timeline. Missing files, duplicate IDs, unsupported modalities and invalid intervals yield errors naming the affected row. Ground-truth labels belong in a separate evaluation table keyed by ID.
2. **Simulate once.** Pin the TRIBE revision, weights and preprocessing. Preserve the current image protocol as a reference mode. For timed media, save active tracks, cropping, stimulus-relative timestamps, and the upstream timing compensation actually applied. Text inputs record the upstream speech and word-timing preparation. Store each signal as a finite floating-point array of time by vertex, with units, hemisphere order, mesh identity and average-subject designation. Keep all samples so each decoder can select its declared interval. [TRIBE v2 input and timing conventions](https://github.com/facebookresearch/tribev2)
3. **Decode a saved response.** A decoder declares its checkpoint, accepted signal space, subject assumptions, sampling interval, normalization, time aggregation, and output type. Its inference function receives signal values and required geometry/timing metadata. It has no access to source filenames, labels, transcripts or TRIBE’s internal stimulus embeddings. A retrieval decoder also receives the same frozen candidate gallery for every query. Attach the opaque row ID to the result after scoring.
4. **Export and replay.** Write one response array per stimulus, a machine-readable run manifest, and a long-form results table containing stimulus ID, decoder revision, interval, output kind, candidate ID or term, rank and score type. A generated image, when supported, also records its file and random seed. Preserve completed simulations after decoder failures. Resume by validating source, model, protocol and output hashes. Changing a decoder reuses valid responses and produces a separate decoding run.

## Decoder choices and compatibility

**Ranked words for the first end-to-end run.** Gradec’s GC-LDA decoder can load a previously fitted model and surface topic maps, then score vocabulary words from a cortical map. Its terms describe associations learned from neuroimaging literature. Recovering the exact word someone read or heard would be a different task requiring a stimulus-word decoder and matched evaluation data. Pin the released assets, select a response window in advance, and implement the documented map preprocessing. Match the template, resolution, hemisphere ordering and medial-wall mask. Verify the adapter against Gradec’s own scoring on a reference map before interpreting scores on TRIBE data. Treat the resulting weights as ranking scores. [Gradec decoder implementation](https://gradec.readthedocs.io/en/latest/_modules/gradec/decode.html) · [Published decoding workflow](https://github.com/NBCLab/gradient-decoding)

**Retrieved images.** A visual decoder predicts an image representation from the brain signal and compares it with representations of a declared image gallery. Return ranked image IDs and similarity scores, gallery version and gallery size. MindEye provides pretrained weights and a reference retrieval workflow for a particular Natural Scenes Dataset participant. TRIBE supplies an average-subject cortical surface, while that checkpoint expects the participant’s selected voxel responses. Direct reshaping cannot establish the anatomical or functional correspondence. Prefer a released checkpoint with a matching surface contract. If a subject-specific adapter is necessary, fit it on paired calibration data, freeze it, and evaluate on disjoint source images. Report such runs as calibrated transfer and document calibration costs. Mark this decoder unavailable until the reference example, alignment and held-out test can be run. [MindEye checkpoint and retrieval workflow](https://github.com/MedARC-AI/fMRI-reconstruction-NSD)

**Generated images.** A generative decoder could produce a new picture conditioned on the signal. Give reconstructions their own output type and evaluation. A gallery thumbnail always carries its retrieved image ID. A generated sample carries its checkpoint, seed and conditioning provenance.

## Acceptance and scientific evaluation

| Check | Passing evidence |
|---|---|
| Submission demo | On a clean installation, process a manifest of previously unseen images with real TRIBE weights and the pretrained word decoder. Every valid ID has a reloadable signal and ranked terms. Record install steps, hardware, elapsed time and peak memory. |
| Geometry and timing | A known surface fixture preserves hemisphere membership and expected scores. Deliberately swapped hemispheres, incompatible masks or undocumented time windows produce a diagnostic. A timed fixture catches duplicate application of the model’s lag correction. |
| Independent decoding | With source media removed, replay saved signals and recover the same scores within a recorded tolerance. Renaming stimuli and shuffling manifest order preserve per-signal scores. Replacing a signal with another moves the scores with the signal. |
| Semantic evaluation | Freeze the vocabulary, term-to-category mapping and test split before evaluation. Compare face/place discrimination against shuffled labels and a constant-score baseline. Report sample counts, uncertainty and out-of-vocabulary categories. Where an independent measured-response reference exists, report its result separately. |
| Image retrieval | First reproduce the checkpoint’s reference retrieval protocol. Then evaluate simulated queries on a fixed gallery with one correct item per query. Report top-1, top-5, candidate count, chance rates and shuffled-response results. Keep duplicates and variants of one source in a single split. Document known or unknown training overlap. |
| Release and handoff | A new researcher can run their own small dataset, inspect an error and repeat decoding from saved arrays. Distribute original package code, tests and shareable examples under documented terms. Record upstream code, model and data licenses separately. TRIBE v2 code and weights carry CC BY-NC 4.0. [Model card](https://huggingface.co/facebook/tribev2) |

The prototype is complete when a real decoder runs end to end. Scientific performance is a reported result: low accuracy can reveal limits of transfer even when installation, alignment and replay all pass.
