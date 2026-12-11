"""Infer bindings from generated documentation only."""
from pathlib import Path
import sys

parent = Path(__file__).resolve().parent.parent
sys.path.insert(0,str(parent / ("trial03" if (parent/"trial03").exists() else "phase3")))
import run as base

for seed in range(3):
    for version in (2,4):
        line = ("<AmtDtls><TxAmt><Amt>19</Amt></TxAmt></AmtDtls>" if version==2 else
                "<Amt>19</Amt><CdtDbtInd>DBIT</CdtDbtInd>")
        prompt = ("Return a JSON object with the string keys amount and direction. We need one signed amount "
                  "per TxDtls. For amount give the slash-separated relative XML path to its value, starting "
                  "inside TxDtls. For direction give the path to its credit/debit indicator inside TxDtls, or "
                  "the literal PARENT if it inherits the surrounding entry's direction. No leading slash. "
                  "Synthetic example: <Ntry><Amt>95</Amt><CdtDbtInd>CRDT</CdtDbtInd><NtryDtls><TxDtls>"
                  +line+"</TxDtls></NtryDtls></Ntry>. Amt is amount, CdtDbtInd is direction; "
                  "TxAmt is the transaction amount container.")
        base.ask(base.ROOT/f"{seed}-{version}.json",prompt,85100+seed*9+version)
