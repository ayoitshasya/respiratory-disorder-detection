"""Verify the bibliography of the final report against Crossref / arXiv and cache the metadata.

Usage: python fr_refs_fetch.py            -> writes logs/final_report/refs_verified.json
Only titles / first authors / years are sent to the services (no project or personal data).
"""
import json, os, re, sys, time, difflib, urllib.parse, urllib.request
import xml.etree.ElementTree as ET

sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'logs', 'final_report')
os.makedirs(OUT, exist_ok=True)

# key, title, first-author family name, year, optional arXiv id, group
SPEC = [
    # ---- the 40 papers of the literature comparison (Task 9) ----
    ("pramono17", "Automatic adventitious respiratory sound analysis: A systematic review", "Pramono", 2017, None),
    ("aykanat17", "Classification of lung sounds using convolutional neural networks", "Aykanat", 2017, None),
    ("serbes18", "An automated lung sound preprocessing and classification system based on spectral analysis methods", "Serbes", 2018, None),
    ("jakovljevic18", "Hidden Markov model based respiratory sound classification", "Jakovljevic", 2018, None),
    ("chambres18", "Automatic detection of patient with respiratory diseases using lung sound analysis", "Chambres", 2018, None),
    ("bardou18", "Lung sounds classification using convolutional neural networks", "Bardou", 2018, None),
    ("kochetov18", "Noise masking recurrent neural network for respiratory sound classification", "Kochetov", 2018, None),
    ("messner18", "Crackle and breathing phase detection in lung sounds with deep bidirectional gated recurrent neural networks", "Messner", 2018, None),
    ("rocha19", "An open access database for the evaluation of respiratory sound classification algorithms", "Rocha", 2019, None),
    ("ma19", "LungBRN: A smart digital stethoscope for detecting respiratory disease using bi-ResNet deep learning algorithm", "Ma", 2019, None),
    ("perna19", "Deep auscultation: Predicting respiratory anomalies and diseases via recurrent neural networks", "Perna", 2019, "1907.05708"),
    ("demir20", "Convolutional neural networks based efficient approach for classification of lung diseases", "Demir", 2020, None),
    ("acharya20", "Deep neural network for respiratory sound classification in wearable devices enabled by patient specific model tuning", "Acharya", 2020, "2004.08287"),
    ("yang20", "Adventitious respiratory classification using attentive residual neural networks", "Yang", 2020, None),
    ("ma20", "LungRN+NL: An improved adventitious lung sound classification using non-local block ResNet neural network with mixup data augmentation", "Ma", 2020, None),
    ("shuvo20", "A lightweight CNN model for detecting respiratory diseases from lung auscultation sounds using EMD-CWT-based hybrid scalogram", "Shuvo", 2020, "2009.04402"),
    ("ngo20", "Deep learning framework applied for predicting anomaly of respiratory sounds", "Ngo", 2020, "2012.13668"),
    ("pham20", "Inception-based network and multi-spectrogram ensemble applied for predicting respiratory anomalies and lung diseases", "Pham", 2020, "2012.13699"),
    ("kong20", "PANNs: Large-scale pretrained audio neural networks for audio pattern recognition", "Kong", 2020, None),
    ("pham21", "CNN-MoE based framework for classification of respiratory anomalies and lung disease detection", "Pham", 2021, None),
    ("gairola21", "RespireNet: A deep neural network for accurately detecting abnormal lung sounds in limited data setting", "Gairola", 2021, "2011.00196"),
    ("li21", "LungAttn: Advanced lung sound classification using attention mechanism with dual TQWT and triple STFT spectrogram", "Li", 2021, None),
    ("xu21", "ARSC-Net: Adventitious respiratory sound classification network using parallel paths with channel-spatial attention", "Xu", 2021, None),
    ("hsu21", "Benchmarking of eight recurrent neural network variants for breath phase and adventitious sound detection on a self-developed open-access lung sound database HF_Lung_V1", "Hsu", 2021, None),
    ("gong21", "AST: Audio spectrogram transformer", "Gong", 2021, "2104.01778"),
    ("ren22", "Prototype learning for interpretable respiratory sound analysis", "Ren", 2022, "2110.03536"),
    ("chang22", "Example-based explanations with adversarial attacks for respiratory sound analysis", "Chang", 2022, "2203.16141"),
    ("wang22", "A domain transfer based data augmentation method for automated respiratory classification", "Wang", 2022, None),
    ("pham22", "An ensemble of deep learning frameworks for predicting respiratory anomalies", "Pham", 2022, "2201.03054"),
    ("nguyen22", "Lung sound classification using co-tuning and stochastic normalization", "Nguyen", 2022, "2108.01991"),
    ("moummad23", "Pretraining respiratory sound representations using metadata and contrastive learning", "Moummad", 2023, "2210.16192"),
    ("bae23", "Patch-Mix contrastive learning with audio spectrogram transformer on respiratory sound classification", "Bae", 2023, "2305.14032"),
    ("kim23aft", "Adversarial fine-tuning using generated respiratory sound to address class imbalance", "Kim", 2023, "2311.06480"),
    ("kim24sg", "Stethoscope-guided supervised contrastive learning for cross-domain adaptation on respiratory sound classification", "Kim", 2024, "2312.09603"),
    ("kim24rep", "RepAugment: Input-agnostic representation-level augmentation for respiratory sound classification", "Kim", 2024, "2405.02996"),
    ("kim24bts", "BTS: Bridging text and sound modalities for metadata-aided respiratory sound classification", "Kim", 2024, "2406.06786"),
    ("he24", "Multi-view spectrogram transformer for respiratory sound classification", "He", 2024, "2311.09655"),
    ("zhang24", "Towards open respiratory acoustic foundation models: Pretraining and benchmarking", "Zhang", 2024, "2406.16148"),
    ("abadade24", "Empowering healthcare: TinyML for precise lung disease classification", "Abadade", 2024, None),
    ("isik25", "Geometry-aware optimization for respiratory sound classification", "Isik", 2025, "2512.22564"),
    # ---- background: clinical, signal processing, machine learning, embedded ----
    ("sarkar15", "Auscultation of the respiratory system", "Sarkar", 2015, None),
    ("bohadana14", "Fundamentals of lung auscultation", "Bohadana", 2014, None),
    ("pasterkamp97", "Respiratory sounds: advances beyond the stethoscope", "Pasterkamp", 1997, None),
    ("sovijarvi00", "Characteristics of breath sounds and adventitious respiratory sounds", "Sovijarvi", 2000, None),
    ("gurung11", "Computerized lung sound analysis as diagnostic aid for the detection of abnormal lung sounds: a systematic review and meta-analysis", "Gurung", 2011, None),
    ("palaniappan13", "Machine learning in lung sound analysis: a systematic review", "Palaniappan", 2013, None),
    ("rao19", "Acoustic methods for pulmonary diagnosis", "Rao", 2019, None),
    ("gbd23", "Global burden of chronic respiratory diseases and risk factors, 1990-2019: an update from the Global Burden of Disease Study 2019", "GBD 2019 Chronic Respiratory Diseases Collaborators", 2023, None),
    ("davis80", "Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences", "Davis", 1980, None),
    ("butterworth30", "On the theory of filter amplifiers", "Butterworth", 1930, None),
    ("kingma15", "Adam: A method for stochastic optimization", "Kingma", 2015, "1412.6980"),
    ("lin20", "Focal loss for dense object detection", "Lin", 2020, None),
    ("ioffe15", "Batch normalization: Accelerating deep network training by reducing internal covariate shift", "Ioffe", 2015, "1502.03167"),
    ("he16", "Deep residual learning for image recognition", "He", 2016, "1512.03385"),
    ("hu18", "Squeeze-and-excitation networks", "Hu", 2018, "1709.01507"),
    ("park19", "SpecAugment: A simple data augmentation method for automatic speech recognition", "Park", 2019, "1904.08779"),
    ("caruana97", "Multitask learning", "Caruana", 1997, None),
    ("hinton15", "Distilling the knowledge in a neural network", "Hinton", 2015, "1503.02531"),
    ("jacob18", "Quantization and training of neural networks for efficient integer-arithmetic-only inference", "Jacob", 2018, "1712.05877"),
    ("david21", "TensorFlow Lite Micro: Embedded machine learning for TinyML systems", "David", 2021, "2010.08678"),
    ("zhang17hello", "Hello Edge: Keyword spotting on microcontrollers", "Zhang", 2017, "1711.07128"),
    ("lin20mcunet", "MCUNet: Tiny deep learning on IoT devices", "Lin", 2020, "2007.10319"),
    ("banbury21", "MLPerf Tiny benchmark", "Banbury", 2021, "2106.07597"),
    ("howard17", "MobileNets: Efficient convolutional neural networks for mobile vision applications", "Howard", 2017, "1704.04861"),
    ("allen07", "Photoplethysmography and its application in clinical physiological measurement", "Allen", 2007, None),
    ("tamura14", "Wearable photoplethysmographic sensors - past and present", "Tamura", 2014, None),
    ("mcfee15", "librosa: Audio and music signal analysis in Python", "McFee", 2015, None),
    ("virtanen20", "SciPy 1.0: fundamental algorithms for scientific computing in Python", "Virtanen", 2020, None),
    ("harris20", "Array programming with NumPy", "Harris", 2020, None),
    ("abadi16", "TensorFlow: Large-scale machine learning on heterogeneous distributed systems", "Abadi", 2016, "1603.04467"),
    ("chen16", "XGBoost: A scalable tree boosting system", "Chen", 2016, "1603.02754"),
    ("hershey17", "CNN architectures for large-scale audio classification", "Hershey", 2017, "1609.09430"),
    ("gemmeke17", "Audio Set: An ontology and human-labeled dataset for audio events", "Gemmeke", 2017, None),
    ("han16", "Deep compression: Compressing deep neural networks with pruning, trained quantization and Huffman coding", "Han", 2016, "1510.00149"),
    ("lai18", "CMSIS-NN: Efficient neural network kernels for Arm Cortex-M CPUs", "Lai", 2018, "1801.06601"),
]


def sim(a, b):
    n = lambda s: re.sub(r'[^a-z0-9 ]', '', s.lower())
    return difflib.SequenceMatcher(None, n(a), n(b)).ratio()


def get(url, accept=None):
    req = urllib.request.Request(url, headers={'User-Agent': 'report-reference-check/1.0'})
    with urllib.request.urlopen(req, timeout=25) as r:
        return r.read()


def crossref(title, author, year):
    q = urllib.parse.urlencode({'query.bibliographic': f'{title} {author}', 'rows': 5,
                                'select': 'DOI,title,volume,issue,page,container-title,issued,author,type,article-number,event'})
    data = json.loads(get('https://api.crossref.org/works?' + q))
    best = None
    for it in data['message']['items']:
        t = (it.get('title') or [''])[0]
        s = sim(t, title)
        y = (it.get('issued', {}).get('date-parts') or [[0]])[0][0]
        if s >= 0.82 and (best is None or s > best[0]):
            best = (s, it, y)
    return best


def arxiv(aid):
    root = ET.fromstring(get(f'http://export.arxiv.org/api/query?id_list={aid}'))
    ns = {'a': 'http://www.w3.org/2005/Atom'}
    e = root.find('a:entry', ns)
    if e is None:
        return None
    return dict(title=' '.join(e.find('a:title', ns).text.split()),
                authors=[a.find('a:name', ns).text for a in e.findall('a:author', ns)],
                year=int(e.find('a:published', ns).text[:4]))


def main():
    out = {}
    for key, title, author, year, aid in SPEC:
        rec = dict(key=key, title=title, author=author, year=year, arxiv=aid)
        try:
            b = crossref(title, author, year)
        except Exception as ex:
            b = None
            rec['crossref_error'] = str(ex)[:80]
        if b:
            s, it, y = b
            rec['crossref'] = dict(score=round(s, 3), doi=it.get('DOI'), title=(it.get('title') or [''])[0],
                                   container=(it.get('container-title') or [''])[0], volume=it.get('volume'), issue=it.get('issue'),
                                   page=it.get('page') or it.get('article-number'), year=y, type=it.get('type'),
                                   authors=[(a.get('given', ''), a.get('family', a.get('name', ''))) for a in it.get('author', [])],
                                   event=(it.get('event') or {}).get('name'))
        if aid:
            try:
                rec['arxiv_meta'] = arxiv(aid)
            except Exception as ex:
                rec['arxiv_error'] = str(ex)[:80]
        out[key] = rec
        c = rec.get('crossref')
        am = rec.get('arxiv_meta')
        print(f"{key:14s} crossref={'%.2f %s' % (c['score'], c['doi']) if c else '-':45s} arxiv={'ok' if am else '-'}"
              + (f" t_arxiv_sim={sim(am['title'], title):.2f}" if am else ''))
        time.sleep(0.3)
    with open(os.path.join(OUT, 'refs_verified.json'), 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
