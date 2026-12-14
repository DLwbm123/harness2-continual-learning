"""Offline reproduction from anonymous outcomes only."""
import curve_report
import time_report
import factor_report
import compare
import native_report
import support_report
import decision_report
import batch_report
import error_report
import cross_report


if __name__=='__main__':
    curve_report.main()
    time_report.main()
    factor_report.main()
    compare.run()
    native_report.main()
    support_report.main()
    decision_report.main()
    batch_report.main()
    error_report.main()
    cross_report.main()
