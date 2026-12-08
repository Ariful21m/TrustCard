"""TrustCard: trustworthy clinical risk prediction (calibration, external validation, decision curves,
conformal prediction, subgroup analysis and model cards)."""
__version__ = "0.1.0"

from .model import RiskModel  # noqa: E402
from .metrics import summary  # noqa: E402

__all__ = ["RiskModel", "summary", "__version__"]
