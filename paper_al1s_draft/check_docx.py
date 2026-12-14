"""Validate a .docx's main parts against the Office XML schemas, then render
it to PDF with LibreOffice and to PNG pages with PyMuPDF.

Usage: python check_docx.py file.docx out_dir [--pages 1-3] [--no-render]
"""
import os
import subprocess
import sys
import zipfile

import fitz
from lxml import etree

# Folder with the Office Open XML schemas (ISO/IEC 29500-4), only needed for --validate.
SCHEMAS = os.environ.get('OOXML_SCHEMAS', 'schemas')
SOFFICE = r'C:\Program Files\LibreOffice\program\soffice.exe'


def validate(path):
    xsd = os.path.join(SCHEMAS, 'wml.xsd')
    with open(xsd, 'rb') as f:
        schema = etree.XMLSchema(etree.parse(f, parser=etree.XMLParser(), base_url=xsd))
    ok = True
    with zipfile.ZipFile(path) as z:
        for part in ('word/document.xml', 'word/styles.xml', 'word/numbering.xml',
                     'word/settings.xml', 'word/footer1.xml'):
            doc = etree.fromstring(z.read(part))
            if schema.validate(doc):
                print(f'valid   {part}')
            else:
                ok = False
                errors = list(schema.error_log)
                print(f'INVALID {part}: {len(errors)} errors')
                for e in errors[:8]:
                    print(f'   line {e.line}: {e.message[:300]}')
    return ok


def render(path, out_dir, pages=None):
    os.makedirs(out_dir, exist_ok=True)
    subprocess.run([SOFFICE, '--headless', '--convert-to', 'pdf', '--outdir', out_dir, path],
                   check=True, capture_output=True, timeout=240)
    pdf = os.path.join(out_dir, os.path.splitext(os.path.basename(path))[0] + '.pdf')
    doc = fitz.open(pdf)
    print(f'{pdf}: {doc.page_count} pages')
    lo, hi = 1, doc.page_count
    if pages:
        a, _, b = pages.partition('-')
        lo, hi = int(a), int(b or a)
    for n in range(lo, min(hi, doc.page_count) + 1):
        pix = doc[n - 1].get_pixmap(dpi=110)
        name = os.path.join(out_dir, f'page-{n:02d}.png')
        pix.save(name)
    return doc.page_count


if __name__ == '__main__':
    path, out_dir = sys.argv[1], sys.argv[2]
    pages = None
    if '--pages' in sys.argv:
        pages = sys.argv[sys.argv.index('--pages') + 1]
    if '--validate' in sys.argv:
        validate(path)
    with zipfile.ZipFile(path) as z:            # at least: every part is well-formed XML
        for name in z.namelist():
            if name.endswith('.xml') or name.endswith('.rels'):
                etree.fromstring(z.read(name))
    print('all XML parts well-formed')
    if '--no-render' not in sys.argv:
        render(path, out_dir, pages)
