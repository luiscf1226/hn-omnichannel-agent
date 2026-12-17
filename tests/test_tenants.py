from datetime import datetime
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from hn_agent.cli import main as cli_main
from hn_agent.settings import REPO_ROOT
from hn_agent.tenants import TenantRegistry, load_tenant

TENANTS = REPO_ROOT / "tenants"


def _variant(tmp_path: Path, mutate) -> Path:
    data = yaml.safe_load((TENANTS / "clinica-santa-lucia.yaml").read_text(encoding="utf-8"))
    data["knowledge_docs"] = []
    mutate(data)
    path = tmp_path / "tenant.yaml"
    path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    return path


def test_three_demo_tenants_load_and_are_marked_fictional():
    registry = TenantRegistry.from_dir(TENANTS)
    assert {t.vertical for t in registry.all()} == {"clinic", "restaurant", "professional_services"}
    assert all(t.fictional and "(DEMO)" in t.name for t in registry.all())


def test_template_is_a_valid_tenant():
    assert load_tenant(TENANTS / "_template.yaml").id == "my-business"


def test_registry_resolves_meta_asset_ids():
    registry = TenantRegistry.from_dir(TENANTS)
    assert registry.by_asset_id("100000000000002").id == "baleadas-dona-tencha"
    assert registry.by_asset_id("300000000000003").id == "bufete-mejia-paz"
    assert registry.by_asset_id("999") is None


@pytest.mark.parametrize(
    "mutate, fragment",
    [
        (lambda d: d["hours"].update(mon=["8-17"]), "must look like"),
        (lambda d: d["hours"].update(mon=["17:00-08:00"]), "ends before it starts"),
        (lambda d: d["catalog"].append(dict(d["catalog"][0])), "skus must be unique"),
        (lambda d: d["booking"].update(default_service="nope"), "default_service"),
        (lambda d: d.update(knowledge_docs=["missing.md"]), "knowledge doc not found"),
        (lambda d: d.update(unexpected_key=1), "Extra inputs are not permitted"),
        (lambda d: d["catalog"][0].update(price_hnl=-1), "greater than or equal to 0"),
        (lambda d: d["tone"].update(formality="ustedes"), "usted"),
    ],
)
def test_invalid_tenant_configs_are_rejected(tmp_path, mutate, fragment):
    with pytest.raises(ValidationError) as err:
        load_tenant(_variant(tmp_path, mutate))
    assert fragment in str(err.value)


def test_duplicate_meta_asset_ids_are_rejected():
    tenant = load_tenant(TENANTS / "clinica-santa-lucia.yaml")
    clone = tenant.model_copy(update={"id": "another-clinic"})
    with pytest.raises(ValueError, match="claimed by two tenants"):
        TenantRegistry([tenant, clone])


def test_business_hours_and_next_opening():
    clinic = load_tenant(TENANTS / "clinica-santa-lucia.yaml")
    tz = clinic.tz
    assert clinic.is_open(datetime(2026, 3, 2, 10, 0, tzinfo=tz))
    assert not clinic.is_open(datetime(2026, 3, 2, 17, 0, tzinfo=tz))  # closing time is exclusive
    assert not clinic.is_open(datetime(2026, 3, 1, 10, 0, tzinfo=tz))  # Sunday
    saturday_afternoon = datetime(2026, 3, 7, 13, 0, tzinfo=tz)
    assert clinic.next_opening(saturday_afternoon) == datetime(2026, 3, 9, 8, 0, tzinfo=tz)
    assert "domingo: cerrado" in clinic.hours_summary("es")


def test_cli_validate(capsys, tmp_path):
    assert cli_main(["validate"]) == 0
    assert capsys.readouterr().out.count("OK") == 3
    bad = _variant(tmp_path, lambda d: d["hours"].update(mon=["25:00-26:00"]))
    assert cli_main(["validate", str(bad)]) == 1
