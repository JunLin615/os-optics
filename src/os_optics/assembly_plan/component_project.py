"""Bind a Project instance to the same optical release as the component library."""

from .._vendor.shared_contracts.design_catalog.enums import DeliveredForm
from ..local.catalog import load_project, load_public_catalog
from .optics import mounted_by_opensci, orderable
from .translation_stage_plan import _digest


def require_mounting(product, geometry_only=False):
    """Only an explicit geometry trial can use a separately supplied bare optic without a mounting offer."""
    from .component_trials import TrialError

    if type(geometry_only) is not bool:
        raise TrialError("INVALID_GEOMETRY_ONLY")
    if not orderable(product) or product.delivery_form is DeliveredForm.HOUSED or (
        not geometry_only and not mounted_by_opensci(product)
    ):
        raise TrialError(
            "OPTIC_MOUNTING_UNAVAILABLE",
            sku=product.optical_sku,
            commercial_readiness=product.commercial_readiness.value,
            opensci_mounting=product.mounting.value,
            delivered_form=product.delivery_form.value,
        )


def catalog_optic(project, instance, optical, *, lens=False, geometry_only=False):
    """Return a component, catalog product and replay evidence. Each solver still checks physical fit."""
    from .component_trials import TrialError

    if not isinstance(instance, str) or not instance.strip():
        raise TrialError("PROJECT_INSTANCE_REQUIRED")
    design = load_project(project)
    if design.configurations:
        raise TrialError("CONFIGURATION_NOT_SELECTED")
    component = next((c for c in design.components if c.instance_id == instance), None)
    if component is None or component.product is None or (lens and component.optical_role != "lens"):
        raise TrialError("PROJECT_CATALOG_LENS_REQUIRED" if lens else "PROJECT_CATALOG_OPTIC_REQUIRED", instance=instance)
    if not optical:
        raise TrialError("OPTICAL_CATALOG_REQUIRED")
    catalog = load_public_catalog(optical)
    for part in design.components:
        version = part.product.catalog_version if part.product is not None else None
        if version is not None and version != catalog.catalog_version:
            raise TrialError("CATALOG_VERSION_MISMATCH", required=version, available=catalog.catalog_version)
    ref = component.product
    product = catalog.get(ref.optical_sku)
    if product is None:
        raise TrialError("OPTICAL_SKU_NOT_PUBLISHED", sku=ref.optical_sku)
    if component.optical_role.value not in product.design_roles:
        raise TrialError("PRODUCT_ROLE_MISMATCH", sku=ref.optical_sku, role=component.optical_role.value)
    require_mounting(product, geometry_only)
    pin = dict(
        project_sha256=_digest(project),
        instance=instance,
        optical_sku=ref.optical_sku,
        catalog_version=catalog.catalog_version,
        pose=component.nominal_pose.model_dump(mode="json"),
    )
    if geometry_only:
        pin.update(
            geometry_only=True,
            commercial_readiness=product.commercial_readiness.value,
            opensci_mounting=product.mounting.value,
            delivered_form=product.delivery_form.value,
        )
    return component, product, pin
