"""Appendices of the final report."""
import io
import fitz
import fr_src as S
import fr_ch3b
from fr_lib import *

A = 'D:/respiratory-disorder-detection-main/excp_assignments/'
POC_SUBS = [
    (r'\s*\((?:see |in )?[Ss]ections? [\d.]+(?:(?:,| and) [\d.]+)*\)', ''),
    (r'[Ss]ections? [\d.]+(?:(?:,| and) [\d.]+)*', 'the bring-up log (Chapter 4)'),
    (r'\s*\(\d{1,2}\.\d(?:,\s?\d{1,2}\.\d)*\)', ''),
]


def pdf_pages(path, dpi=130):
    d = fitz.open(path)
    out = []
    for p in d:
        out.append(p.get_pixmap(dpi=dpi).tobytes('png'))
    return out


def build(r):
    # ------------------------------------------------------------------ A publications
    r.chapter("Author\u2019s Publications and DOI Details", label='A')
    r.para('Two IEEE-format documents were prepared from the measured results of the project: the preprint-ready manuscript and the final paper. Both are produced by the same script from the same data files, so their numbers cannot differ; the final paper omits the test-protocol subsection and the service-layer table, which are in this report.')
    r.h(2, 'Title, authors and abstract')
    r.table([
        ['Field', 'Content'],
        ['Title', 'PulmoScan: Window-Corrected Respiratory Sound Classification and a Compute Budget for an ESP32-S3 Auscultation Device'],
        ['Authors', 'Hasya Abburi (Dept. of Information Technology), Tanisha Lohiya (Dept. of Information Technology), Somin Shah (Dept. of Electronics and Computer Engineering), Preksha Bhandari (Dept. of Electronics and Computer Engineering), K. J. Somaiya College of Engineering'],
        ['Keywords', 'respiratory sound classification, ICBHI, edge AI, ESP32-S3, TinyML, patient-independent evaluation'],
        ['Suggested category and licence', 'Zenodo: Publication > Preprint (or TechRxiv: Signal Processing and Analysis / Biomedical Engineering); CC BY 4.0'],
        ['Status of the DOI', '**Not yet assigned.** The manuscript has not been uploaded to a preprint server: a DOI can only be created by publishing the paper, which requires the consent of all four authors. The DOI and the date of the record page are to be entered below after upload.'],
    ], caption='Preprint metadata and DOI status', old='meta', kv=True, widths=[1.5, 5.0])
    r.table([
        ['DOI proof (to be completed after upload)', ''],
        ['DOI', '[[to be filled after upload]]'],
        ['Link', 'https://doi.org/[[DOI]]'],
        ['Server and date of the record page', '[[server]]  /  [[date]]'],
        ['Screenshot of the record page (title, DOI, date) attached', '[[ ]]  Yes   [[ ]]  No'],
    ], caption='DOI proof sheet', old='doi', kv=True, header=False, widths=[3.2, 3.3])
    r.para('Acceptable proof is a screenshot of the preprint server\u2019s record page showing the title, the DOI (for example 10.5281/zenodo.\u2026 or 10.36227/techrxiv.\u2026) and the publication date, or the DOI link itself; a DOI that does not resolve to the paper is not valid proof. '
           'After the upload the final paper is rebuilt with the DOI in its footer with the generator script (source/t24_paper.py, option --doi).', size=11)
    r.h(2, 'The final paper')
    r.para('The four pages of the IEEE two-column paper are reproduced below as submitted (before a DOI exists).')
    for i, png in enumerate(pdf_pages(A + 'Task29_IEEE_Paper_Final.pdf'), 1):
        r.figure(png, f'IEEE-format paper, page {i} of 4.', width=5.6, max_h=8.4)
    r.h(2, 'Choosing the preprint server')
    b = S.sec('T24', 'Choosing the preprint server', 'Submission steps') if False else None
    r.para('Servers that assign a DOI and do not require peer review include Zenodo (immediate DOI, versions of the same record keep the DOI), TechRxiv (IEEE; moderated, a few days) and Research Square. SSRN is not required. Current terms must be checked on each site before submission.', size=11)

    # ------------------------------------------------------------------ B certificates
    r.chapter('Awards and Certificates', label='B')
    r.para('No award or certificate had been received at the time of writing. This appendix is reserved for certificates of participation, competition awards or paper acceptances, to be inserted by the group before submission.')
    r.table([['Certificate / award', 'Awarding body', 'Date', 'Member(s)'], ['[[to be added]]', '', '', ''], ['', '', '', '']],
            caption='Awards and certificates (to be completed)', old='awards', widths=[2.6, 1.9, 0.8, 1.2])

    # ------------------------------------------------------------------ C advertisement
    r.chapter('Product Advertisement and Viva Material', label='C')
    r.para('A short product advertisement (84 s) and a viva defence deck (19 slides with speaker notes and likely questions) were prepared. The advertisement was written so that every statement in it can be traced to evidence; the claim check follows. '
           'The videos use synthetic speech and may be re-recorded with a human voice.')
    b = S.from_h1('T27')
    r.render(b, base=2, tag='T27')

    # ------------------------------------------------------------------ D protocol cards
    r.chapter('Test Protocol Cards', label='D')
    r.para('Each card gives the objective, equipment, input, conditions, number of trials, calculation and acceptance limit of one measure, followed by the recording sheet. HM = hardware measure (to be executed on the built board), SM = software measure. '
           'The status of each measure after the test execution is in Table {ref:T21|Table 21.2}.')
    b = S.sec('T10', 'Hardware protocol cards', 'Execution plan')
    r.render(b, base=2, tag='T10')

    # ------------------------------------------------------------------ E design files
    r.chapter('Design Files', label='E')
    r.para('Complete listings of the design tables that are summarised in Chapter 3: the netlist, the ESP32-S3 pin map, the bill of materials, the coordinates of the main parts and the data dictionary of the data-flow diagram. '
           'The machine-readable originals are in the design_files folder (pin map and BOM as CSV, schema as SQL, API as YAML, diagrams as draw.io files).')
    r.flush_deferred('design')
    r.flush_deferred('flow')
    b = S.sec('T13', 'Files delivered')
    r.render(b, base=2, tag='T13')

    # ------------------------------------------------------------------ F raw data
    r.chapter('Raw Performance Data', label='F')
    r.para('Raw data of the test execution of 24 October 2026: one row per trial in the Excel workbook (with live formulas) and in the CSV files of the log folder. The numbers in Chapter 4 are computed from these data by script.')
    b = S.sec('T21', 'Measurements and raw observations', 'File index')
    r.render(b, base=2, tag='T21')

    # ------------------------------------------------------------------ G run instructions, inventory
    r.chapter('How to Run, Files and Open Issues', label='G')
    r.h(2, 'Running the firmware logic, backend and dashboard on a PC')
    b = S.sec('T15', 'How to run it', 'Sample input and output')
    r.render(b, base=2, tag='T15')
    r.h(2, 'Main functions (code excerpts)')
    b = S.sec('T15', 'The main functions', 'Module descriptions')
    r.render(b, base=2, tag='T15')
    r.h(2, 'Proof-of-concept build settings, bandwidth budget and bridge error codes')
    r.flush_deferred('poc')
    r.h(2, 'Running the ESP32 proof of concept')
    b = S.sec('POC', 'Running the proof of concept', 'References')
    r.render(b, base=2, tag='POC', subs=POC_SUBS)
    r.h(2, 'Reproducing the numbers and the files of the project')
    b = S.sec('T28', 'Files and how to reproduce', 'Defect and open-issue register')
    r.render(b, base=2, tag='T28')
    r.h(2, 'Defect and open-issue register')
    b = S.body('T28', 'Defect and open-issue register')
    r.render(b, base=2, tag='T28')
    r.h(2, 'Development method and disclosure')
    b = S.body('POC', 'Development method and disclosure', 'Running the proof of concept')
    r.render(b, base=2, tag='POC')

    # ------------------------------------------------------------------ H user manual
    r.chapter('User Operating Manual', label='H')
    r.para('The manual describes the designed operation of the PulmoScan device (Rev A.1) and the operation of the server and dashboard. The device procedures are written from the design and have not been performed because the board was not built; the server and dashboard procedures were executed.')
    b = S.from_h1('T26')
    r.render(b, base=2, tag='T26')

    # ------------------------------------------------------------------ I contributions
    r.chapter('Individual Contributions and Declaration of Assistance', label='I')
    r.para('Each member states their own contribution. The table below is a draft assembled from the repository and the earlier task submissions; each member must correct and complete their own row before signing. Rows marked [to be completed] contain only what the repository evidence allows to be said.')
    b = S.sec('T28', 'Group members and individual contributions', 'Abstract')
    b = [x for x in b if x[0] in ('tbl', 'cap', 'p')][1:]
    r.render([x for x in b if not (x[0] == 'p' and x[2] and x[2][0][0].startswith('Every member'))], base=3, tag='T28')
    r.h(2, 'Signatures')
    r.table([['Name', 'Programme', 'Signature', 'Date'], ['Hasya Abburi', 'LY IT', '', ''], ['Tanisha Lohiya', 'LY IT', '', ''], ['Somin Shah', 'LY EXCP', '', ''],
             ['Preksha Bhandari', 'LY EXCP', '', ''], ['Guide / faculty', '', '', '']], caption='Signature sheet (blank on purpose)', old='sign', widths=[2.0, 1.2, 2.2, 1.1])

    # ------------------------------------------------------------------ J mapping
    r.chapter('Mapping of Classroom Tasks to Report Sections', label='J')
    r.para('The report was assembled from the classroom assignments (Tasks 1\u201331) and the work in the project workspace. Tasks 1, 2, 7 and 8 had no document in the workspace; their content was written from the project record.')
    r.table([
        ['Task', 'Subject', 'Where used'],
        ['1, 7', 'Approved title and abstract; introduction', 'Title page, Abstract, Chapter 1 (written from the project record)'],
        ['2, 8', 'Project plan; resources', 'Sections {ref:own|sec_plan} and {ref:own|sec_res} (written from the project record)'],
        ['9', 'Literature comparison (40 papers)', 'Chapter 2, Bibliography, Appendix F (spreadsheet)'],
        ['10', 'Test protocol', 'Section {ref:own|sec_proto}, Appendix D'],
        ['11, 12', 'Architecture block diagrams; workflow, state and data diagrams', 'Sections {ref:own|sec_arch}, {ref:own|sec_flow}'],
        ['13', 'Implementation-ready design files', 'Sections {ref:own|sec_hwdesign}, {ref:own|sec_swdesign}, Appendix E'],
        ['14', 'Simulation validation record', 'Section {ref:own|sec_sim}'],
        ['15\u201319', 'Core source code; PCB and UI; assembly and storage; integration; casing and deployment', 'Section {ref:own|sec_impl}, Appendix G'],
        ['20', 'Operational prototype', 'Section {ref:own|sec_proto_demo}'],
        ['21, 22', 'Raw performance data; results, graphs, calculations', 'Sections {ref:own|sec_cov}, {ref:own|sec_meas}, Appendix F'],
        ['23', 'Literature-based performance analysis', 'Section {ref:own|sec_lit_cmp}'],
        ['24, 29', 'IEEE manuscript, preprint pack, final paper and DOI proof', 'Appendix A'],
        ['25', 'Evidence-based conclusion', 'Chapter 5'],
        ['26', 'User operating manual', 'Appendix H'],
        ['27, 30', 'Advertisement; viva slides', 'Appendix C'],
        ['28', 'Final technical report (earlier version)', 'Chapters 3\u20135, Appendices G, I'],
        ['31', 'Final demonstration', 'Section {ref:own|sec_proto_demo}'],
        ['\u2013', 'ESP32 proof-of-concept technical report (17 Nov 2026)', 'Sections {ref:own|sec_poc}, {ref:own|sec_pocres}, Appendix G'],
        ['16-19 (detail)', 'Placement, routing, UI screens, assembly, storage checks, integration evidence, casing drawings, deployment', 'Appendices K, L'],
    ], caption='Classroom tasks and their use in this report', old='map', widths=[0.7, 2.9, 2.9])

    # ------------------------------------------------------------------ K implementation records, L supplementary figures
    r.chapter('Implementation Records', label='K')
    r.para('Detailed records of the implementation summarised in Section {ref:own|sec_impl}: PCB layout and user interface, assembly and data storage, end-to-end integration, casing and deployment package. Each part states what was built, what was simulated and what was not verified.')
    fr_ch3b.impl_records(r)
    r.chapter('Supplementary Figures', label='L')
    r.para('Figures that support Chapters 3 and 4 but would interrupt their argument: the remaining flowcharts and timing diagram, the original LTspice screenshots, the PCB copper layers, further screens of the dashboard and further views of the casing.')
    r.flush_deferred('supp')


def acknowledgements(r):
    r.unnumbered_chapter('Acknowledgements')
    r.paras(
        'We thank our guide, [[Guide name]], for guidance and encouragement throughout the project, and the faculty and the Head of the Department of '
        'Electronics and Computer Engineering of K. J. Somaiya College of Engineering for the laboratory and computing facilities. We thank the organisers of the ICBHI 2017 Scientific Challenge and the creators of the '
        'respiratory sound database for making a benchmark open to everyone, and the authors of the papers reviewed here, whose tables made a patient-independent comparison possible.',
        'Large parts of the generators, tests, documents, firmware and dashboard code of the later phase of the project were produced with an AI coding assistant (Claude Code) working from the group\u2019s repository and under the authors\u2019 direction; the authors performed every action on the physical board, '
        'reviewed the output and remain responsible for the content. This statement is to be adjusted to the disclosure rules of the course.')
