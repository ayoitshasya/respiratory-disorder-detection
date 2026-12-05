"""Front matter of the final report: title page, certificates, declaration, abstract, contents, lists, nomenclature."""
from docx.shared import Pt, Inches
from fr_lib import *

TITLE = 'PulmoScan: AI-Based Respiratory Disorder Detection Using Audio and Sensors'
STUDENTS = [('Hasya Abburi', 'IT'), ('Tanisha Lohiya', 'IT'), ('Somin Shah', 'EXCP'), ('Preksha Bhandari', 'EXCP')]
GUIDE = 'Guide name'
YEARS = '2026-27'
KEYWORDS = ('respiratory sound classification, ICBHI 2017, convolutional neural network, edge AI, ESP32-S3, TinyML, '
            'photoplethysmography, patient-independent evaluation, auscultation')


def _c(r, text, size=12, bold=False, after=6, before=0, italic=False, align=C):
    p = r.doc.add_paragraph()
    p.paragraph_format.alignment = align
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.space_before = Pt(before)
    p.paragraph_format.line_spacing = 1.0
    r._runs_from_markup(p, text, size=size, bold=bold, italic=italic)
    return p


def title_page(r, logo_top, logo_kjsce):
    p = _c(r, '', after=0)
    p.add_run().add_picture(logo_top, width=Inches(2.55))
    _c(r, '', after=10)
    _c(r, TITLE, 24, True, after=6)
    _c(r, 'Submitted In Partial Fulfillment of Requirements', 15, after=0)
    _c(r, 'For the Degree Of', 15, after=6)
    _c(r, 'Bachelor of Technology', 22, True, after=0)
    _c(r, '(Electronics and Computer Engineering / Information Technology)', 15, True, after=8)
    _c(r, 'By', 15, after=4)
    for n, prog in STUDENTS:
        _c(r, n, 20, True, after=0)
        _c(r, f'Roll No: [[Roll No.]]   ({prog})', 13, after=6)
    _c(r, 'Guide', 15, after=0, before=4)
    _c(r, f'[[{GUIDE}]]', 22, True, after=10)
    p = _c(r, '', after=6)
    p.add_run().add_picture(logo_kjsce, width=Inches(2.55))
    _c(r, 'Somaiya Vidyavihar University', 15, after=0)
    _c(r, 'Vidyavihar, Mumbai - 400 077', 15, after=0)
    _c(r, YEARS, 15, after=0)


def _uni_header(r, first=False):
    p = _c(r, 'Somaiya Vidyavihar University', 16, True, after=10, before=0)
    if not first:
        p.paragraph_format.page_break_before = True
    _c(r, 'K. J. Somaiya College of Engineering', 16, True, after=18)


def certificates(r):
    names = ', '.join(n for n, _ in STUDENTS[:-1]) + ' and ' + STUDENTS[-1][0]
    _uni_header(r, first=True)
    _c(r, 'Certificate', 14, True, after=14)
    r.para(f'This is to certify that the dissertation report entitled **{TITLE}** is bona fide record of the project work done by '
           f'{names} in the year {YEARS} under the guidance of [[{GUIDE}]] of Department of {r.dept} in partial fulfillment of '
           f'requirement for the Degree of Bachelor of Technology of Somaiya Vidyavihar University.', size=14, line_spacing=1.5) if False else None
    p = r.para(f'This is to certify that the dissertation report entitled **{TITLE}** is bona fide record of the project work done by '
               f'{names} in the year {YEARS} under the guidance of [[{GUIDE}]] of Department of {r.dept} in partial fulfillment of '
               f'requirement for the Degree of Bachelor of Technology of Somaiya Vidyavihar University.', size=14, align=J, after=60)
    p.paragraph_format.line_spacing = 1.4
    t = r.doc.add_table(rows=1, cols=2)
    for c, txt in zip(t.rows[0].cells, ('Guide/Co-guide', 'Head of the Department')):
        c.text = ''
        pp = c.paragraphs[0]
        pp.alignment = C
        r._run(pp, '_________________', 14)
        pp2 = c.add_paragraph()
        pp2.alignment = C
        r._run(pp2, txt, 14)
    _c(r, '', after=40)
    _c(r, '_________________', 14, after=0, align=L)
    _c(r, 'Principal', 14, after=40, align=L)
    _c(r, 'Date:', 14, after=6, align=L)
    _c(r, 'Place: Mumbai-77', 14, align=L)

    _uni_header(r)
    _c(r, 'Certificate of Approval of Examiners', 14, True, after=14)
    p = r.para(f'We certify that this dissertation report entitled **{TITLE}** is bona fide record of project work done by {names}.',
               size=14, align=J, after=6)
    p.paragraph_format.line_spacing = 1.4
    p = r.para('This project is approved for the award of Degree of Bachelor of Technology of Somaiya Vidyavihar University.',
               size=14, align=J, after=50)
    p.paragraph_format.line_spacing = 1.4
    _c(r, '_________________', 14, after=0)
    _c(r, 'Internal Examiner', 14, after=40)
    _c(r, '_________________', 14, after=0)
    _c(r, 'External Examiner', 14, after=50)
    _c(r, 'Date:', 14, after=6, align=L)
    _c(r, 'Place: Mumbai-77', 14, align=L)

    _uni_header(r)
    _c(r, 'DECLARATION', 12, True, after=10)
    p = r.para('We declare that this written report submission represents the work done based on our and / or others’ ideas with adequately '
               'cited and referenced the original source. We also declare that we have adhered to all principles of intellectual property, '
               'academic honesty and integrity as we have not misinterpreted or fabricated or falsified any idea/data/fact/source/original '
               'work/ matter in my submission.', size=12, align=J, after=10)
    p.paragraph_format.line_spacing = 1.4
    p = r.para('We understand that any violation of the above will be cause for disciplinary action by the college and may evoke the penal '
               'action from the sources which have not been properly cited or from whom proper permission is not sought.', size=12, align=J, after=14)
    p.paragraph_format.line_spacing = 1.4
    t = r.doc.add_table(rows=2, cols=2)
    table_borders(t, color='000000', sz=6)
    for i in range(4):
        c = t.rows[i // 2].cells[i % 2]
        c.text = ''
        pp = c.paragraphs[0]
        pp.alignment = C
        pp.paragraph_format.space_before = Pt(26)
        r._run(pp, '______________________________', 12)
        for txt, sp in (('Signature of the Student', 0), ('', 0), ('_______________________________', 8), ('Roll No.', 0)):
            q = c.add_paragraph()
            q.alignment = C
            q.paragraph_format.space_after = Pt(0)
            q.paragraph_format.space_before = Pt(sp)
            r._run(q, txt, 12, bold=(txt in ('Signature of the Student', 'Roll No.')))
        c.paragraphs[0].paragraph_format.space_after = Pt(0)
        shade_none = None
    _c(r, '', after=24)
    _c(r, 'Date:', 12, True, after=8, align=L)
    _c(r, 'Place: Mumbai-77', 12, True, align=L)


ABSTRACT = [
    'Auscultation of the chest is the first examination in respiratory medicine, yet it depends on a trained listener, a quiet room and a '
    'subjective judgement that is rarely recorded. This project, PulmoScan, takes automatic lung-sound classification from a trained neural '
    'network towards a low-cost, battery-powered auscultation device. The work covers (i) a from-scratch multitask convolutional neural network '
    'that labels respiratory cycles of the ICBHI 2017 database as Normal, Crackle, Wheeze or Both with a patient-independent split; (ii) a C '
    'firmware core for an ESP32-S3 that reproduces the training pre-processing and runs the measurement session logic; (iii) a Flask backend and '
    'React dashboard that store, display and label sessions; and (iv) the hardware design – power, microphone, PCB layout, casing – '
    'together with a proof of concept on real sensors (ESP32, MAX30102, ICS-43434) streaming live to the dashboard.',
    'The objective of the report is to document the design, implementation, verification and evaluation of this system and to compare it with '
    '40 published studies on respiratory-sound analysis. A literature comparison of those studies showed that no study reports on-device latency '
    'or energy, which fixed the quantities that PulmoScan had to measure itself. A 23-measure test protocol (13 hardware, 10 software) was written; '
    'its software part was executed and exposed three real defects in the prototype backend, which were corrected.',
    'Results show that widening the analysis window from 63 to 192 frames, which recovers 92.9 % of every respiratory cycle instead of 38 %, '
    'raised the official ICBHI validation score from 46.65 ± 7.07 % to 53.86 ± 0.34 % (three seeds each) at no extra parameters. This '
    'score lies inside the range of from-scratch systems in the literature (47.0–56.8 %) and 1.4–9.7 points below pre-trained transformers. '
    'The C firmware features match the Python training pipeline within one int8 step on all 50 test vectors (largest element error 0.027 z-score '
    'units). The adopted model needs 346.9 MMAC per window and does not meet the real-time budget on the ESP32-S3 at an assumed 150 MMAC/s '
    '(calculated duty 160 %), whereas a half-width variant (88.5 MMAC, 48 %) fits but is untrained. After the corrections the backend answered '
    '30 of 30 invalid inputs as documented (prototype: 12 of 30). On the bench the ESP32 proof of concept streams photoplethysmography and '
    'microphone level live over one USB cable, records 16 kHz clips and passes them to the unchanged analysis path.',
    'The report is explicit about limits: all classification figures are validation results (the held-out test split was not evaluated), the '
    'PulmoScan board and casing exist as design files and simulations only, SpO₂ is uncalibrated, and the system is a research prototype, not '
    'a medical device.',
]


def abstract(r):
    r.front_heading('Abstract')
    for t in ABSTRACT:
        p = r.para(t, size=12, align=J)
        p.paragraph_format.line_spacing = 1.3
    p = r.para(f'**Key words:** {KEYWORDS}.', size=12, align=J)


def contents(r):
    r.front_heading('Contents')
    r.toc(r'TOC \o "1-2" \h \z \u', 'Right-click and choose Update Field to build the table of contents.')
    r.front_heading('List of Figures')
    r.toc(r'TOC \f F \l "3-3" \h \z', 'Update field to build the list of figures.')
    r.front_heading('List of Tables')
    r.toc(r'TOC \f T \l "3-3" \h \z', 'Update field to build the list of tables.')


NOMEN = [
    ('Abbreviations', None),
    ('ADC', 'Analog-to-digital converter'), ('API', 'Application programming interface (REST, HTTP/JSON)'),
    ('AST', 'Audio Spectrogram Transformer'), ('BLE', 'Bluetooth Low Energy'), ('BOM', 'Bill of materials'),
    ('CNN', 'Convolutional neural network'), ('CRC', 'Cyclic redundancy check'), ('DSP', 'Digital signal processing'),
    ('ESP-NN', 'Espressif neural-network kernel library'), ('FSM', 'Finite-state machine'), ('GAP / GMP', 'Global average / global max pooling'),
    ('HAL', 'Hardware-abstraction layer'), ('HM / SM', 'Hardware measure / software measure of the test protocol (HM-1 … HM-13, SM-1 … SM-10)'),
    ('HR', 'Heart rate'), ('I²C / I²S / SPI', 'Inter-integrated circuit / inter-IC sound / serial peripheral interface'),
    ('ICBHI', 'International Conference on Biomedical and Health Informatics (2017 respiratory-sound challenge and database)'),
    ('IMU', 'Inertial measurement unit'), ('LDO', 'Low-dropout regulator'), ('MAC / MMAC', 'Multiply-accumulate operation / millions of MACs'),
    ('MEMS', 'Micro-electro-mechanical system'), ('MFCC', 'Mel-frequency cepstral coefficients'), ('PCB', 'Printed circuit board'),
    ('PPG', 'Photoplethysmography'), ('PSRAM', 'Pseudo-static RAM (external memory of the ESP32-S3 module)'),
    ('SpO₂', 'Peripheral oxygen saturation estimated by pulse oximetry'), ('SRAM', 'Static RAM (internal memory)'),
    ('STFT', 'Short-time Fourier transform'), ('TFLite / TFLM', 'TensorFlow Lite / TensorFlow Lite Micro'), ('TinyML', 'Machine learning on microcontrollers'),
    ('Symbols and quantities', None),
    ('Se', 'Sensitivity: correctly classified abnormal cycles (Crackle, Wheeze, Both pooled) / all abnormal cycles [%]'),
    ('Sp', 'Specificity: correctly classified Normal cycles / all Normal cycles [%]'),
    ('Score', 'Official ICBHI 2017 score = (Se + Sp) / 2 [%]'),
    ('Macro score', 'Macro-averaged one-vs-rest balanced accuracy (continuity metric of Semesters 6 and 7) [%]'),
    ('n_fft, hop', 'FFT length (2048) and hop length (256 samples) of the log-mel spectrogram'),
    ('f_s', 'Sampling rate (16 kHz)'), ('dBFS', 'Decibels relative to digital full scale'),
    ('z', 'z-score unit: feature value standardised to zero mean and unit variance'),
    ('t_r', 'Rise time of an I²C edge [ns]'), ('V_min', 'Minimum voltage of the 3.3 V rail during a load step [V]'),
    ('p95', '95th percentile of a set of repeated measurements'),
]


def nomenclature(r):
    r.front_heading('Nomenclature')
    t = r.doc.add_table(rows=0, cols=2)
    fixed_layout(t)
    for a, b in NOMEN:
        row = t.add_row()
        cant_split(row)
        c0, c1 = row.cells
        c0.width, c1.width = Inches(1.5), Inches(5.0)
        for cell in (c0, c1):
            cell.text = ''
            cell.paragraphs[0].paragraph_format.space_after = Pt(2)
            cell.paragraphs[0].paragraph_format.line_spacing = 1.0
            cell.paragraphs[0].alignment = L
        if b is None:
            c0.merge(c1)
            r._run(c0.paragraphs[0], a, 12, bold=True)
            c0.paragraphs[0].paragraph_format.space_before = Pt(8)
        else:
            r._run(c0.paragraphs[0], a, 11.5, bold=True)
            r._runs_from_markup(c1.paragraphs[0], b, size=11.5)
    for gc, w in zip(t._tbl.tblGrid.findall(qn('w:gridCol')), (1.5, 5.0)):
        gc.set(qn('w:w'), str(int(w * 1440)))
