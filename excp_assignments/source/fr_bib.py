"""IEEE-style bibliography of the final report, built from logs/final_report/refs_verified.json
(Crossref / arXiv metadata fetched by fr_refs_fetch.py). *text* marks italics.
Entries with MANUAL strings were checked by hand against the publisher/arXiv record (see notes)."""
import json, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
_J = json.load(open(os.path.join(HERE, '..', 'logs', 'final_report', 'refs_verified.json'), encoding='utf-8'))

MANUAL = {
    # hand-checked (Crossref DOI record, arXiv listing, or classic reference whose details are not in Crossref)
    'davis80': 'S. B. Davis and P. Mermelstein, "Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences," *IEEE Trans. Acoust., Speech, Signal Process.*, vol. 28, no. 4, pp. 357–366, Aug. 1980, doi: 10.1109/TASSP.1980.1163420.',
    'caruana97': 'R. Caruana, "Multitask learning," *Mach. Learn.*, vol. 28, no. 1, pp. 41–75, Jul. 1997, doi: 10.1023/A:1007379606734.',
    'acharya20': 'J. Acharya and A. Basu, "Deep neural network for respiratory sound classification in wearable devices enabled by patient specific model tuning," *IEEE Trans. Biomed. Circuits Syst.*, vol. 14, no. 3, pp. 535–544, Jun. 2020, doi: 10.1109/TBCAS.2020.2981172.',
    'kong20': 'Q. Kong, Y. Cao, T. Iqbal, Y. Wang, W. Wang, and M. D. Plumbley, "PANNs: Large-scale pretrained audio neural networks for audio pattern recognition," *IEEE/ACM Trans. Audio, Speech, Lang. Process.*, vol. 28, pp. 2880–2894, 2020, doi: 10.1109/TASLP.2020.3030497.',
    'serbes18': 'G. Serbes, S. Ulukaya, and Y. P. Kahya, "An automated lung sound preprocessing and classification system based on spectral analysis methods," in *Precision Medicine Powered by pHealth and Connected Health (IFMBE Proc.)*, vol. 66, Springer, 2018, pp. 45–49, doi: 10.1007/978-981-10-7419-6_8.',
    'jakovljevic18': 'N. Jakovljević and T. Lončar-Turukalo, "Hidden Markov model based respiratory sound classification," in *Precision Medicine Powered by pHealth and Connected Health (IFMBE Proc.)*, vol. 66, Springer, 2018, pp. 39–43, doi: 10.1007/978-981-10-7419-6_7.',
    'aykanat17': 'M. Aykanat, Ö. Kılıç, B. Kurt, and S. Saryal, "Classification of lung sounds using convolutional neural networks," *EURASIP J. Image Video Process.*, vol. 2017, Art. no. 65, 2017, doi: 10.1186/s13640-017-0213-2.',
    'kochetov18': 'K. Kochetov *et al.*, "Noise masking recurrent neural network for respiratory sound classification," in *Artificial Neural Networks and Machine Learning – ICANN 2018 (LNCS 11141)*, Springer, 2018, pp. 208–217, doi: 10.1007/978-3-030-01424-7_21.',
    'demir20': 'F. Demir, A. Sengur, and V. Bajaj, "Convolutional neural networks based efficient approach for classification of lung diseases," *Health Inf. Sci. Syst.*, vol. 8, Art. no. 4, 2020, doi: 10.1007/s13755-019-0091-3.',
    'pham20': 'L. Pham, H. Phan, A. Schindler, R. King, A. Mertins, and I. McLoughlin, "Inception-based network and multi-spectrogram ensemble applied to predict respiratory anomalies and lung diseases," in *Proc. 43rd Annu. Int. Conf. IEEE Eng. Med. Biol. Soc. (EMBC)*, 2021, pp. 253–256, doi: 10.1109/EMBC46164.2021.9629857.',
    'ngo20': 'D. Ngo, L. Pham, A. Nguyen, B. Phan, K. Tran, and T. Nguyen, "Deep learning framework applied for predicting anomaly of respiratory sounds," in *Proc. Int. Symp. Electr. Electron. Eng. (ISEE)*, 2021, pp. 42–47, doi: 10.1109/ISEE51682.2021.9418742.',
    'butterworth30': 'S. Butterworth, "On the theory of filter amplifiers," *Wireless Eng.*, vol. 7, pp. 536–541, 1930.',
    'kingma15': 'D. P. Kingma and J. Ba, "Adam: A method for stochastic optimization," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2015, arXiv:1412.6980.',
    'ioffe15': 'S. Ioffe and C. Szegedy, "Batch normalization: Accelerating deep network training by reducing internal covariate shift," in *Proc. 32nd Int. Conf. Mach. Learn. (ICML)*, 2015, pp. 448–456, arXiv:1502.03167.',
    'hinton15': 'G. Hinton, O. Vinyals, and J. Dean, "Distilling the knowledge in a neural network," arXiv:1503.02531, 2015.',
    'david21': 'R. David *et al.*, "TensorFlow Lite Micro: Embedded machine learning for TinyML systems," in *Proc. Mach. Learn. Syst. (MLSys)*, vol. 3, 2021, arXiv:2010.08678.',
    'zhang17hello': 'Y. Zhang, N. Suda, L. Lai, and V. Chandra, "Hello Edge: Keyword spotting on microcontrollers," arXiv:1711.07128, 2017.',
    'lin20mcunet': 'J. Lin, W.-M. Chen, Y. Lin, J. Cohn, C. Gan, and S. Han, "MCUNet: Tiny deep learning on IoT devices," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, vol. 33, 2020, arXiv:2007.10319.',
    'banbury21': 'C. R. Banbury *et al.*, "MLPerf Tiny benchmark," in *Proc. NeurIPS Datasets and Benchmarks Track*, 2021, arXiv:2106.07597.',
    'howard17': 'A. G. Howard *et al.*, "MobileNets: Efficient convolutional neural networks for mobile vision applications," arXiv:1704.04861, 2017.',
    'chen16': 'T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min.*, 2016, pp. 785–794, arXiv:1603.02754.',
    'han16': 'S. Han, H. Mao, and W. J. Dally, "Deep compression: Compressing deep neural networks with pruning, trained quantization and Huffman coding," in *Proc. Int. Conf. Learn. Represent. (ICLR)*, 2016, arXiv:1510.00149.',
    'lai18': 'L. Lai, N. Suda, and V. Chandra, "CMSIS-NN: Efficient neural network kernels for Arm Cortex-M CPUs," arXiv:1801.06601, 2018.',
    'abadi16': 'M. Abadi *et al.*, "TensorFlow: Large-scale machine learning on heterogeneous distributed systems," arXiv:1603.04467, 2016.',
    'kim23aft': 'J.-W. Kim, C. Yoon, M. Toikkanen, S. Bae, and H.-Y. Jung, "Adversarial fine-tuning using generated respiratory sound to address class imbalance," in *NeurIPS 2023 Workshop on Deep Generative Models for Health*, 2023, arXiv:2311.06480.',
    'isik25': 'A. Işık, S. V. Işık, A. F. Işık, and M. Taylan, "Geometry-aware optimization for respiratory sound classification: Enhancing sensitivity with SAM-optimized audio spectrogram transformers," arXiv:2512.22564, 2025.',
    'pasterkamp97': 'H. Pasterkamp, S. S. Kraman, and G. R. Wodicka, "Respiratory sounds: Advances beyond the stethoscope," *Am. J. Respir. Crit. Care Med.*, vol. 156, no. 3, pp. 974–987, Sep. 1997, doi: 10.1164/ajrccm.156.3.9701115.',
    'gbd23': 'S. Momtazmanesh *et al.*, "Global burden of chronic respiratory diseases and risk factors, 1990–2019: An update from the Global Burden of Disease Study 2019," *eClinicalMedicine*, vol. 59, p. 101936, May 2023, doi: 10.1016/j.eclinm.2023.101936.',
    'virtanen20': 'P. Virtanen *et al.*, "SciPy 1.0: Fundamental algorithms for scientific computing in Python," *Nat. Methods*, vol. 17, no. 3, pp. 261–272, 2020, doi: 10.1038/s41592-019-0686-2.',
    'harris20': 'C. R. Harris *et al.*, "Array programming with NumPy," *Nature*, vol. 585, no. 7825, pp. 357–362, Sep. 2020, doi: 10.1038/s41586-020-2649-2.',
    'lin20': 'T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal loss for dense object detection," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 42, no. 2, pp. 318–327, Feb. 2020, doi: 10.1109/TPAMI.2018.2858826.',
    'mcfee15': 'B. McFee *et al.*, "librosa: Audio and music signal analysis in Python," in *Proc. 14th Python in Science Conf. (SciPy)*, 2015, pp. 18–25, doi: 10.25080/Majora-7b98e3ed-003.',
    'bohadana14': 'A. Bohadana, G. Izbicki, and S. S. Kraman, "Fundamentals of lung auscultation," *N. Engl. J. Med.*, vol. 370, no. 8, pp. 744–751, Feb. 2014, doi: 10.1056/NEJMra1302901.',
}
DROP = {'sovijarvi00'}  # not found in Crossref; not used


def _initials(given):
    parts = []
    for tok in re.split(r'\s+', given.strip()):
        if not tok:
            continue
        sub = [s for s in tok.split('-') if s]
        parts.append('-'.join(s[0].upper() + '.' for s in sub))
    return ' '.join(parts)


def _authors(lst):
    names = [f"{_initials(g)} {f}".strip() for g, f in lst]
    if len(names) > 6:
        return names[0] + ' *et al.*'
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return ' and '.join(names)
    return ', '.join(names[:-1]) + ', and ' + names[-1]


def _pages(p):
    return p.replace('-', '–') if p else None


MON = ['Jan.', 'Feb.', 'Mar.', 'Apr.', 'May', 'Jun.', 'Jul.', 'Aug.', 'Sep.', 'Oct.', 'Nov.', 'Dec.']


def build(key):
    if key in MANUAL:
        return MANUAL[key]
    r = _J[key]
    c = r.get('crossref')
    if c:
        au = _authors(c['authors'])
        title = c['title'].rstrip('.')
        cont = c['container']
        typ = c['type']
        s = f'{au}, "{title},"'
        cont = cont.replace('&amp;', '&')
        if typ == 'proceedings-article':
            s += f' in *Proc. {cont}*, {c["year"]}'
            if c.get('page'):
                pg = _pages(c['page'])
                s += (', pp. ' if '–' in pg else ', p. ') + pg
        elif typ == 'book-chapter':
            s += f' in *{cont}*, {c["year"]}'
            if c.get('page'):
                s += ', pp. ' + _pages(c['page'])
        else:
            s += f' *{cont}*'
            if c.get('volume'):
                s += f', vol. {c["volume"]}'
            if c.get('issue'):
                s += f', no. {c["issue"]}'
            if c.get('page'):
                pg = _pages(c['page'])
                s += (', pp. ' if '–' in pg else ', Art. no. ') + pg
            s += f', {c["year"]}'
        s += f', doi: {c["doi"]}.'
        return s
    a = r.get('arxiv_meta')
    if a:
        au = _authors([(' '.join(n.split()[:-1]), n.split()[-1]) for n in a['authors']])
        return f'{au}, "{a["title"]}," arXiv:{r["arxiv"]}, {a["year"]}.'
    raise KeyError(key)


KEYS = [k for k in _J if k not in DROP]


def entry(key):
    return build(key)


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    for k in KEYS:
        print(f'{k:14s} {build(k)}')
