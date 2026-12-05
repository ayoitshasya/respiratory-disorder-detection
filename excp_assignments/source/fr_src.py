"""Access to the blocks of the task documents (and the Sem 7 brief) used by the final report."""
import os
from fr_blocks import extract

A = 'D:/respiratory-disorder-detection-main/excp_assignments/'
BRIEF = 'D:/LY_Project_hardware/PulmoScan_Sem7_Brief_Rev2_Corrected.docx'
FILES = {
    'T9': 'Task09_Half_Pyramid_Measurement_Comparison.docx', 'T10': 'Task10_Experimental_Test_Protocol.docx',
    'T11': 'Task11_System_Architecture_Block_Diagram.docx', 'T12': 'Task12_Workflow_and_State_Diagrams.docx',
    'T13': 'Task13_Implementation_Ready_Design_Files.docx', 'T14': 'Task14_Simulation_Validation_Record.docx',
    'T15': 'Task15_Core_Source_Code.docx', 'T16': 'Task16_Physical_Layout_and_UI.docx',
    'T17': 'Task17_Assembly_and_Data_Storage.docx', 'T18': 'Task18_End_to_End_Integration.docx',
    'T19': 'Task19_Enclosure_CAD_and_Deployment.docx', 'T20': 'Task20_Operational_Prototype.docx',
    'T21': 'Task21_Raw_Performance_Data.docx', 'T22': 'Task22_Results_Graphs_and_Calculations.docx',
    'T23': 'Task23_Literature_Performance_Analysis.docx', 'T24': 'Task24_IEEE_Manuscript.docx',
    'T25': 'Task25_Evidence_Based_Conclusion.docx', 'T26': 'Task26_User_Operating_Manual.docx',
    'T27': 'Task27_Advertisement_Script_and_Contribution.docx', 'T28': 'Task28_Final_Technical_Report.docx',
    'T31': 'Task31_Final_Demonstration_Document.docx', 'POC': 'PulmoScan_ESP32_PoC_Technical_Report.docx',
}
_c = {}


def _m(a, b):
    return a == b or a.startswith(b)


def blocks(key):
    if key not in _c:
        path = BRIEF if key == 'BRIEF' else A + FILES[key]
        _c[key] = extract(path)
    return _c[key]


def sec(key, start, end=None):
    """blocks from heading `start` (inclusive) up to heading `end` (exclusive; None = to the end). Matching on the
    heading text without number; first match only."""
    b = blocks(key)
    i0 = next(i for i, x in enumerate(b) if x[0] == 'h' and _m(x[2], start))
    if end is None:
        return b[i0:]
    i1 = next(i for i, x in enumerate(b) if i > i0 and x[0] == 'h' and _m(x[2], end))
    return b[i0:i1]


def body(key, start, end=None):
    """like sec() but without the leading heading"""
    return sec(key, start, end)[1:]


def from_h1(key, start=None):
    """blocks from the first heading (or from heading `start`) to the end"""
    b = blocks(key)
    if start is None:
        i0 = next(i for i, x in enumerate(b) if x[0] == 'h')
        return b[i0:]
    i0 = next(i for i, x in enumerate(b) if x[0] == 'h' and _m(x[2], start))
    return b[i0:]
