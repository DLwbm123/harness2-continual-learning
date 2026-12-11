"""Derive data-minimized input views and totals from the pinned public tests."""
import json
import os
import sys
import urllib.request
import xml.etree.ElementTree as ET
from decimal import Decimal
from pathlib import Path

REV = "c688df7e66a28e58edef0177b12d044d6286cfc9"
FILES = ("test-camt053", "test-camt053-no-ntry", "test-camt053-txdtls", "test-camt054")


def main():
    if not os.environ.get("HTTPS_PROXY") or os.getenv("NO_PROXY") or os.getenv("no_proxy"):
        raise SystemExit("Set HTTPS_PROXY and empty NO_PROXY before retrieving fixtures")
    tests = []
    for name in FILES:
        url = (f"https://raw.githubusercontent.com/OCA/bank-statement-import/{REV}/"
               f"account_statement_import_camt/tests/samples/{name}")
        with urllib.request.urlopen(url, timeout=25) as response:
            root = ET.parse(response).getroot()
        ns = root.tag.split("}")[0][1:]
        projected = ET.Element("Document", xmlns=ns)
        amounts = {}
        for src in root.findall(".//{*}Ntry"):
            dst = ET.SubElement(projected, "Ntry")
            amount = src.find("{*}Amt")
            currency = amount.attrib["Ccy"]
            direction = src.findtext("{*}CdtDbtInd")
            status = src.findtext("{*}Sts/{*}Cd") or src.findtext("{*}Sts")
            assert currency.isascii() and currency.isalpha() and len(currency) == 3
            assert direction in ("CRDT","DBIT") and status in ("BOOK","PDNG","INFO")
            val = Decimal(amount.text)
            if status == "BOOK":
                amounts[currency] = amounts.get(currency, 0) + (val if direction == "CRDT" else -val)
            ET.SubElement(dst, "Amt", Ccy=currency).text = str(val)
            ET.SubElement(dst, "CdtDbtInd").text = direction
            st = ET.SubElement(dst, "Sts")
            if src.find("{*}Sts/{*}Cd") is not None:
                st = ET.SubElement(st, "Cd")
            st.text = status
        tests.append(dict(name=name, xml=ET.tostring(projected, encoding="unicode"),
                          expected={c:str(v) for c,v in amounts.items()}))
    Path(sys.argv[1]).write_text(json.dumps(tests))


if __name__ == "__main__":
    main()
