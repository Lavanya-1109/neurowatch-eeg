# Viva preparation: NeuroWatch

**1. What problem does it solve?** It reads 1-second windows of EEG and says whether they show a seizure.
It could assist neurologists by watching long recordings automatically.

**2. What is EEG?** Electroencephalogram: voltage measured on the scalp (or brain surface) that reflects
electrical activity of neurons. Here it is a single-channel signal sampled at about 173.6 Hz.

**3. Describe the dataset.** Bonn University data via UCI/Kaggle: 500 recordings, each 23.6 s, cut into 23
segments of 178 samples = 11,500 rows, 5 balanced classes (seizure, tumour-region interictal, healthy-region
interictal, healthy eyes closed, healthy eyes open).

**4. Why split by recording and not randomly?** Segments from one recording are nearly identical in style.
A random split puts siblings in train and test, so the model memorises recordings instead of learning seizures
(data leakage). We measured it: @@leak_rand@@ random vs @@leak_group@@ by recording on 5 classes.

**5. Why is there a validation set?** To choose models and the alarm threshold without touching the test set.
The test set is used once at the end so the final numbers are unbiased.

**6. What features did you use and why?** Time statistics, Hjorth parameters, line length and relative band power
(delta, theta, alpha, beta, gamma) because clinicians and literature use them; seizures show high amplitude and
strong low-frequency rhythmic activity.

**7. What does the CNN do differently?** It works on the raw signal and learns its own filters (like learned
band-pass/shape detectors). 3 conv blocks, batch norm, ReLU, pooling, dropout. Augmentation (random gain, noise,
time shift) fights overfitting. We keep absolute amplitude because it is informative.

**8. Why not just report accuracy?** In medicine the two errors cost differently. A missed seizure (false negative)
is worse than a false alarm. So we report sensitivity, specificity, precision, ROC-AUC and the confusion matrix.

**9. Define sensitivity and specificity.** Sensitivity = TP/(TP+FN): fraction of seizures caught. Specificity =
TN/(TN+FP): fraction of normal windows correctly passed.

**10. How did you choose the threshold?** On validation data: among thresholds that catch at least 95% of seizures,
the one with the best sensitivity + specificity (Youden's J). Lower threshold = more seizures caught but more
false alarms.

**11. Why is 5-class accuracy only about @@acc5@@?** Some classes are nearly indistinguishable in one channel: tumour-region
vs healthy-region interictal, and eyes open vs closed. The confusion matrix shows exactly this. Seizure vs rest is
easy (ROC-AUC about @@auc@@).

**12. Which model is best and why an ensemble?** @@best@@ by validation macro-F1. Averaging probabilities of different
models (trees on features, CNN on raw signal) reduces variance and they make different mistakes.

**13. Did deep learning beat classical ML?** Not clearly: the CNN is about equal to Random Forest on this small
dataset (6,900 training segments). Deep nets need more data; hand-crafted features are strong here. Saying this
honestly is a strength.

**14. What is calibration?** Whether a predicted 80% really means right about 80% of the time. We checked with a
reliability diagram and ECE (about @@ece@@).

**15. What is selective prediction / abstention?** The model answers only when confident and defers otherwise. At
confidence at least 0.9 it answers @@sel_cov@@ of segments with @@sel_acc@@ accuracy; the rest go to a doctor.

**16. How do you explain a prediction?** Occlusion: hide a window of the signal, see how much the seizure
probability drops. Big drop means that region mattered. Permutation importance does the same for features
(top: Hjorth complexity, line length).

**17. What are the limitations?** One dataset, one channel, no patient IDs, short curated segments, not clinically
validated. Real-world data from other devices may not transfer (domain shift).

**18. How does the live demo work?** It joins consecutive segments into a trace, slides a 1-second window with 50%
overlap, predicts each window, and raises an alarm when P(seizure) stays above the threshold for N windows in a row.
The stitched scenario joins two real unseen recordings so the true onset is known and we can measure alarm delay.

**19. How would you improve it?** More data and multi-channel EEG, patient-wise validation (CHB-MIT), time-frequency
models, conformal prediction for guaranteed uncertainty, domain adaptation.

**20. Is this research relevant today?** Yes: deep learning for EEG, trustworthy and explainable medical AI,
calibration and uncertainty quantification are active areas.
