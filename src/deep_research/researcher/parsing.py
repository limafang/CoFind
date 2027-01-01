from ..models import PlannerResponse
from ..utils.json import extract_json


def parse_response(raw):
    return PlannerResponse.from_dict(extract_json(raw))
