"""Reference list shared by Tasks 23, 24, 28, 29, 30 (IEEE style).
Titles, venues and years were checked by web search on 2026-10-24 (see `VERIFIED`); page numbers / DOIs are given only where the search results showed them.
Entries marked CHECK have a title confirmed but pages or DOI not confirmed - check them on the publisher page before final submission."""

REFS = {
    "rocha": 'B. M. Rocha et al., "An open access database for the evaluation of respiratory sound classification algorithms," Physiol. Meas., vol. 40, no. 3, 2019, doi: 10.1088/1361-6579/ab03ea.',
    "pramono": 'R. X. A. Pramono, S. Bowyer, and E. Rodriguez-Villegas, "Automatic adventitious respiratory sound analysis: A systematic review," PLoS ONE, vol. 12, no. 5, p. e0177926, 2017.',
    "ma19": 'Y. Ma, X. Xu, Q. Yu, Y. Zhang, Y. Li, J. Zhao, and G. Wang, "LungBRN: A smart digital stethoscope for detecting respiratory disease using bi-ResNet deep learning algorithm," in Proc. IEEE BioCAS, Nara, Japan, 2019, doi: 10.1109/BIOCAS.2019.8919021.',
    "acharya": 'J. Acharya and A. Basu, "Deep neural network for respiratory sound classification in wearable devices enabled by patient specific model tuning," IEEE Trans. Biomed. Circuits Syst., vol. 14, no. 3, pp. 535–544, Jun. 2020, doi: 10.1109/TBCAS.2020.2981172.',
    "yang20": 'Z. Yang, S. Liu, M. Song, E. Parada-Cabaleiro, and B. W. Schuller, "Adventitious respiratory classification using attentive residual neural networks," in Proc. Interspeech, 2020 [pages/DOI: CHECK].',
    "ma20": 'Y. Ma, X. Xu, and Y. Li, "LungRN+NL: An improved adventitious lung sound classification using non-local block ResNet neural network with mixup data augmentation," in Proc. Interspeech, 2020 [pages/DOI: CHECK].',
    "pham21": 'L. Pham, H. Phan, R. Palaniappan, A. Mertins, and I. McLoughlin, "CNN-MoE based framework for classification of respiratory anomalies and lung disease detection," IEEE J. Biomed. Health Inform., vol. 25, no. 8, pp. 2938–2947, Aug. 2021, doi: 10.1109/JBHI.2021.3064237.',
    "gairola": 'S. Gairola, F. Tom, N. Kwatra, and M. Jain, "RespireNet: A deep neural network for accurately detecting abnormal lung sounds in limited data setting," in Proc. IEEE EMBC, 2021 (arXiv:2011.00196) [pages: CHECK].',
    "li21": 'J. Li, J. Yuan, H. Wang, S. Liu, Q. Guo, Y. Ma, Y. Li, L. Zhao, and G. Wang, "LungAttn: Advanced lung sound classification using attention mechanism with dual TQWT and triple STFT spectrogram," Physiol. Meas., 2021 [volume/pages/DOI: CHECK].',
    "pham22": 'L. Pham et al., "An ensemble of deep learning frameworks applied for predicting respiratory anomalies," arXiv:2201.03054, 2022 [published venue: CHECK].',
    "nguyen": 'T. Nguyen and F. Pernkopf, "Lung sound classification using co-tuning and stochastic normalization," IEEE Trans. Biomed. Eng., vol. 69, no. 9, pp. 2872–2882, Sep. 2022.',
    "moummad": 'I. Moummad and N. Farrugia, "Pretraining respiratory sound representations using metadata and contrastive learning," in Proc. IEEE WASPAA, New Paltz, NY, USA, 2023 (arXiv:2210.16192).',
    "bae": 'S. Bae et al., "Patch-Mix contrastive learning with audio spectrogram transformer on respiratory sound classification," in Proc. Interspeech, 2023, pp. 5436–5440, doi: 10.21437/Interspeech.2023-1426.',
    "kim24sg": 'J.-W. Kim, S. Bae, W.-Y. Cho, B. Lee, and H.-Y. Jung, "Stethoscope-guided supervised contrastive learning for cross-domain adaptation on respiratory sound classification," in Proc. IEEE ICASSP, Seoul, Korea, 2024 (arXiv:2312.09603).',
    "kim24bts": 'J.-W. Kim, M. Toikkanen, Y. Choi, S.-E. Moon, and H.-Y. Jung, "BTS: Bridging text and sound modalities for metadata-aided respiratory sound classification," in Proc. Interspeech, 2024 (arXiv:2406.06786).',
    "opera": 'Y. Zhang, T. Xia, J. Han, Y. Wu, G. Rizos, Y. Liu, M. Mosuily, J. Chauhan, and C. Mascolo, "Towards open respiratory acoustic foundation models: Pretraining and benchmarking," in Proc. NeurIPS Datasets and Benchmarks Track, 2024, doi: 10.52202/079017-0849.',
    "ast": 'Y. Gong, Y.-A. Chung, and J. Glass, "AST: Audio spectrogram transformer," in Proc. Interspeech, 2021, pp. 571–575, doi: 10.21437/Interspeech.2021-698.',
    "abadade": 'Y. Abadade, A. Benamar, M. Bagaa, and H. Chaoui, "Empowering healthcare: TinyML for precise lung disease classification," Future Internet, vol. 16, no. 11, p. 391, 2024.',
    "librosa": 'B. McFee et al., "librosa: Audio and music signal analysis in Python," in Proc. 14th Python in Science Conf. (SciPy), 2015, pp. 18–25.',
    "tflm": 'R. David et al., "TensorFlow Lite Micro: Embedded machine learning for TinyML systems," in Proc. Mach. Learn. Syst. (MLSys), vol. 3, 2021.',
}

LAYOUT_NOTE = "Pages/DOIs marked CHECK were not confirmed by the search; the title, authors, venue and year were."


class Cite:
    """numbers references in order of first citation: c('bae') -> '[3]'."""

    def __init__(self):
        self.order = []

    def __call__(self, *keys):
        out = []
        for k in keys:
            if k not in REFS:
                raise KeyError(k)
            if k not in self.order:
                self.order.append(k)
            out.append(str(self.order.index(k) + 1))
        return "[" + ", ".join(out) + "]"

    def listing(self):
        return [f"[{i}] {REFS[k]}" for i, k in enumerate(self.order, 1)]
