# LunarMatch
### Reliability-Aware Adaptive Strategy Selection for Lunar Image Correspondence

LunarMatch is a research prototype that analyses a pair of overlapping lunar images, estimates the difficulty of matching them, selects an available correspondence strategy, and verifies whether the resulting alignment is reliable enough to accept.

## Live prototype

**Try the LunarMatch web application:**  
[https://lunarmatch-dgmxaxxfp83t7phxoapqif.streamlit.app/](https://lunarmatch-dgmxaxxfp83t7phxoapqif.streamlit.app/)

The web demo allows you to:
- Upload two lunar images.
- Enter sensor and imaging metadata, including ground sample distance and Sun angles.
- Run automatic strategy selection or choose an available strategy.
- View the matching decision, reliability metrics, runtime, and alignment preview.

## How it works

The framework follows a reliability-aware pipeline:

1. **Feature extraction:** derives image-pair and metadata characteristics.
2. **Difficulty estimation:** estimates how challenging the image pair is.
3. **Strategy selection:** routes the pair to an available matching method.
4. **Geometric verification:** checks candidate correspondences and estimates achieved reliability.
5. **Accept or abstain:** reports a match only when the verification criteria are met; otherwise, it abstains.

Available strategies in the current demo include classical, invariant, and structural matching. A learned strategy may require additional dependencies and model weights.

## Research scope and limitations

**Important:** The repository's published benchmark is synthetic. The live interface is a software prototype and does not establish validated performance on real Chandrayaan-2 imagery. Real-data validation requires appropriately labelled lunar image pairs and verified imaging metadata.

## Repository structure

The implementation is in the [`lunarmatch/`](./lunarmatch/) directory. See the [detailed implementation README](./lunarmatch/README.md) for setup instructions, benchmark methodology, technical details, and documented deviations from the research design.

## Technology

Python, OpenCV, NumPy, SciPy, scikit-learn, scikit-image, and Streamlit.

---

**Project:** LunarMatch — Reliability-Aware Adaptive Strategy Selection for Lunar Image Correspondence.
