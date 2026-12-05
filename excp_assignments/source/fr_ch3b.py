"""Chapter 3 (part b) - architecture, design, simulation, test protocol, implementation, proof of concept.
Detail that would swamp the chapter is moved to the appendices (deferred keys: design, flow, supp)."""
import fr_src as S
from fr_lib import *

A_ = 'D:/respiratory-disorder-detection-main/excp_assignments/assets/'
POC_SUBS = [
    (r'\s*\((?:see |in )?[Ss]ections? [\d.]+(?:(?:,| and) [\d.]+)*\)', ''),
    (r'[Ss]ections? ([\d.]+) shows exactly', 'Section {ref:own|sec_pocres} shows exactly'),
    (r'[Ss]ections? ([\d.]+)(?:(?:,| and) [\d.]+)*', 'Section {ref:own|sec_pocres}'),
    (r'\(Figure (\d+)\)', ''),
    (r'\s*\(\d{1,2}\.\d(?:,\s?\d{1,2}\.\d)*\)', ''),
]


def build(r):
    # =========================================================== architecture
    r.h(2, 'System architecture', key='sec_arch')
    r.para('The architecture was derived from the objectives and from the numbers measured on the existing software. It is presented as a hardware block diagram, a software block diagram and a '
           'table of principal connections, followed by the measured facts that changed the first architectural assumptions.')
    b = S.sec('T11', 'System at a glance', 'Editable sources and exports')
    r.render(b, base=3, tag='T11', drop_figs={'Fig. 11-3'})

    # =========================================================== workflow
    r.h(2, 'Workflow, state, timing and data design', key='sec_flow')
    r.para('The behaviour of the system is specified by flowcharts of the device firmware and of the backend, a state diagram of the device, timing diagrams, a UML sequence diagram, a data-flow diagram and an entity-relationship diagram, with decisions, errors and '
           'recovery paths shown explicitly. The principal diagrams are given here; the start-up and result flowcharts and the bit-level timing diagram are in Appendix L.')
    b = S.sec('T12', 'Diagram set and how it fits together', 'Editable sources and exports')
    r.render(b, base=3, tag='T12', defer={'Table 12.5': 'flow'}, defer_figs={'Fig. 12-1a': 'supp', 'Fig. 12-1c': 'supp', 'Fig. 12-4a': 'supp', 'Fig. 12-5': 'supp', 'Fig. 12-7a': 'supp'})

    # =========================================================== hardware design
    r.h(2, 'Hardware design', key='sec_hwdesign')
    b = S.body('T13', 'Design basis', 'Hardware design')
    r.render(b, base=2, tag='T13')
    r.para('The complete netlist ({ref:T13|Table 13.4}), the ESP32-S3 pin map ({ref:T13|Table 13.5}) and the bill of materials ({ref:T13|Table 13.7}) are given in Appendix E.')
    b = S.body('T13', 'Hardware design', 'Software design')
    r.render(b, base=2, tag='T13', defer={'Table 13.4': 'design', 'Table 13.5': 'design', 'Table 13.7': 'design'})

    # =========================================================== software design
    r.h(2, 'Software design', key='sec_swdesign')
    b = S.body('T13', 'Software design', 'Files delivered')
    r.render(b, base=2, tag='T13')

    # =========================================================== simulation
    r.h(2, 'Simulation-based validation of the design', key='sec_sim')
    r.para('Before any board was laid out, the most uncertain functions of the design were validated by simulation and by running real code on the PC. The selection rule was cost-if-wrong against the possibility of testing '
           'without hardware. The hardware part uses five LTspice benches re-run for this report (the original screenshots are in Appendix L); the software part uses three proofs of concept: the signal-processing chain on a known test signal, the feasibility of running the CNN on the ESP32-S3, and the evaluation metric on a saved confusion matrix.')
    b = S.sec('T14', 'What was validated and why', 'How to reproduce')
    r.render(b, base=3, tag='T14', defer_figs={'Fig. 14-2': 'supp', 'Fig. 14-3': 'supp', 'Fig. 14-4': 'supp', 'Fig. 14-5': 'supp', 'Fig. 14-6': 'supp'},
             drop_figs={'Fig. 14-8', 'Fig. 14-9'}, drop_sections=('Limitations', 'Part-number and specification checks'))

    # =========================================================== test protocol
    r.h(2, 'Test protocol', key='sec_proto')
    r.para('The test protocol turns the methodology into measurable tests. It defines 23 measures – 13 hardware measures (HM-1 … HM-13) and 10 software measures (SM-1 … SM-10) – and, for each, the objective, equipment, '
           'input, test condition, number of trials, calculation, acceptance limit, and a recording sheet. The protocol cards are reproduced in Appendix D; the general conditions, the measure matrix and the execution plan follow.')
    b = S.sec('T10', 'Scope and link to the methodology', 'Hardware protocol cards')
    r.render(b, base=3, tag='T10')
    b = S.sec('T10', 'Execution plan', 'Data-recording template')
    r.render(b, base=3, tag='T10')

    # =========================================================== implementation
    r.h(2, 'Implementation', key='sec_impl')
    r.para('The design was implemented as far as the available tools allowed. {ref:own|impl_tab} summarises each component, its language or tool, its size and the evidence level; the detailed implementation records \u2013 PCB placement and routing, '
           'assembly instructions, data-storage checks, the integration run, the casing drawings and the deployment package \u2013 are collected in Appendix K, code excerpts are in Appendix G and further figures in Appendix L. Chapter 4 gives the measured results.')
    r.table([
        ['Component', 'Language / tool', 'Size', 'Status and evidence'],
        ['Firmware core (DSP, quality gate, session FSM, JSON, PPG)', 'Portable C; built on the PC with zig cc', '897 lines', 'Built; 46 checks pass; feature parity with the Python pipeline \u2264 1 int8 LSB on 50 vectors'],
        ['Firmware hardware layer and app_main (ESP-IDF drivers)', 'C, ESP-IDF', '804 lines', 'Written from documentation; never compiled (no ESP-IDF, no board)'],
        ['Device simulator, SD importer, model builder', 'Python, ctypes, TFLite', '485 lines', 'Runs the real C core with a synthetic microphone; integration run executed'],
        ['Backend session store, API, labelled export', 'Python, Flask, SQLite', '542 lines', '20 unit tests pass; storage check 27 / 27; 1,000-session load test'],
        ['Dashboard Sessions view', 'React', '330 lines', 'Built; screenshots and timing recorded'],
        ['PCB layout', 'Python generator \u2192 KiCad file', '83 parts, 45 nets', 'Generated; independent script checks (not KiCad DRC); not fabricated'],
        ['Casing', 'CadQuery (STEP / STL)', '8 parts', '12 automated fit checks pass; not printed'],
        ['Deployment package', 'Python, Docker, systemd', '286 lines', 'Smoke test 15 / 15 pass; Docker image never built'],
        ['ESP32 proof of concept', 'Arduino C++, Python bridge, React', '560 + 390 + 283 lines', 'Working on the bench (hardware)'],
    ], caption='Implementation status of the components', old='impl_tab', widths=[2.0, 1.4, 0.9, 2.2])
    r.h(3, 'Firmware core and backend: structure and verification')
    b = S.sec('T15', 'How the code is organised', 'The main functions') + S.sec('T15', 'What was verified, and what was not', 'Problems found while writing and testing the code')
    r.render(b, base=4, tag='T15')
    r.h(3, 'Selected views of the implementation')
    r.figure(A_ + 'fig16_9_pcb_placement.png', 'Generated PCB: placement and connections, top view (72 \u00d7 50 mm, 83 parts, 45 nets).', old='impl_pcb', width=5.2)
    r.figure(A_ + 'fig19_3_exploded.png', 'Casing, exploded view: cover with button caps, PCB, battery and back shell.', old='impl_case', width=5.2)
    r.figure(A_ + 'fig16_2_sessions_valid.png', 'Sessions view of the dashboard with a valid session.', old='impl_ui', width=5.6)

    # =========================================================== proof of concept
    r.h(2, 'Proof of concept on real hardware: ESP32, MAX30102 and ICS-43434', key='sec_poc')
    r.para('Because the Rev A.1 board was not built, a proof of concept was assembled from a development board and two sensor breakouts (28–31 October 2026). It closes the gap between the software, which until then had been exercised only '
           'against a simulated hardware layer, and real sensors, at the smallest possible cost. The classifier runs on the laptop, not on the ESP32. The results and the bring-up log of this work are in Chapter 4.')
    b = S.sec('POC', 'Requirements and design decisions', 'Verification and test evidence')
    r.render(b, base=3, tag='POC', subs=POC_SUBS, defer={'Table 7': 'poc', 'Table 10': 'poc', 'Table 12': 'poc'}, drop_sections=('Power and USB behaviour',))


def impl_records(r):
    """Appendix L - the detailed implementation records of Tasks 16-19 (placement, UI, assembly, storage, integration, casing, deployment)."""
    r.h(2, 'PCB layout and user interface')
    b = S.from_h1('T16')
    r.render(b, base=3, tag='T16', drop_tables={'Table 16.7'},
             defer_figs={'Fig. 16-3': 'supp', 'Fig. 16-4': 'supp', 'Fig. 16-5': 'supp', 'Fig. 16-10': 'supp', 'Fig. 16-11': 'supp', 'Fig. 16-12': 'supp', 'Fig. 16-13': 'supp', 'Fig. 16-14': 'supp'},
             drop_sections=('Editing and exporting', 'Source files'))
    r.h(2, 'Assembly and data storage')
    b = S.from_h1('T17')
    r.render(b, base=3, tag='T17', drop_sections=('Workmanship criteria (what a good joint looks like)', 'Tables and scripts', 'Working check (executed)', 'Photos required (evidence log)'),
             drop_tables={'Table 17.3', 'Table 17.6'}, drop_notes=('Evidence that is still missing',))
    r.h(2, 'End-to-end integration')
    b = S.from_h1('T18')
    r.render(b, base=3, tag='T18', drop_sections=('Integrated files', 'How to repeat the run', 'Device side', 'Import, validation and responses',
                                                     'The demonstration video', 'Hardware integration (still to do)', 'Limits'),
             drop_tables={'Table 18.2', 'Table 18.4', 'Table 18.5'}, defer_figs={'Fig. 18-3': 'supp'}, drop_notes=('[4] backend responses',))
    r.h(2, 'Casing and deployment package')
    b = S.from_h1('T19')
    r.render(b, base=3, tag='T19', defer_figs={'Fig. 19-2': 'supp', 'Fig. 19-4': 'supp', 'Fig. 19-5': 'supp', 'Fig. 19-6': 'supp', 'Fig. 19-7': 'supp'},
             drop_sections=('Not verified', 'Assembly sequence'))
