import sys
from datetime import date, timedelta
from pathlib import Path

from hypothesis import HealthCheck, settings
from hypothesis import strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bondengine import Bond, DayCount, compile_bond  # noqa: E402
from bondengine.dates import add_months  # noqa: E402

settings.register_profile("ci", max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
settings.load_profile("ci")


@st.composite
def compiled_bonds(draw, min_coupon=0.0):
    issue = draw(st.dates(min_value=date(1995, 1, 1), max_value=date(2045, 12, 31)))
    months = draw(st.integers(min_value=1, max_value=600))
    eom = draw(st.booleans())
    maturity = add_months(issue, months, eom)
    if maturity <= issue:
        maturity = issue + timedelta(days=1)
    bond = Bond(
        bond_id="H",
        coupon_rate=draw(st.floats(min_value=min_coupon, max_value=0.20)),
        issue_date=issue,
        maturity_date=maturity,
        frequency=draw(st.sampled_from([1, 2, 4, 12])),
        day_count=draw(st.sampled_from(list(DayCount))),
        end_of_month=eom,
    )
    span = maturity.toordinal() - issue.toordinal()
    settle = date.fromordinal(issue.toordinal() + draw(st.integers(min_value=0, max_value=span - 1)))
    return compile_bond(bond, settle)


yields = st.floats(min_value=-0.05, max_value=0.60)
