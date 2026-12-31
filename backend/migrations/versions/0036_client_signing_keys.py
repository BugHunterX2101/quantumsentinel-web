# Additional terms under AGPL-3.0 section 7: see NOTICE
"""Keys a user holds and signs orders with (services/signing_keys.py).

``key_pairs`` had only pairs the server made and holds. A key made on the
user's own device is a row with a ``fingerprint`` (SHA-256 of the public key)
and no private key, which a check holds it to. Its unique index is what keeps
a key, revoked or not, from being enrolled twice.

An API process of the release before, still running while this is applied,
goes on working: both columns are nullable.

The downgrade refuses once a key was enrolled: without its fingerprint it
could sign no more after the next upgrade.

Revision ID: 0036
Revises: 0035
Create Date: 2026-12-31
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0036"
down_revision: Union[str, Sequence[str], None] = "0035"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column("key_pairs", sa.Column("fingerprint", sa.String(64), nullable=True))
    op.add_column("key_pairs", sa.Column("label", sa.String(80), nullable=True))
    op.create_check_constraint(
        "ck_key_pairs_enrolled", "key_pairs",
        "fingerprint IS NULL OR (private_key IS NULL AND algorithm = 'ML-DSA-65' AND label IS NOT NULL)")
    op.create_index("uq_key_pairs_fingerprint", "key_pairs", ["fingerprint"], unique=True)


def downgrade() -> None:
    op.execute("LOCK TABLE key_pairs IN ACCESS EXCLUSIVE MODE")
    enrolled = op.get_bind().execute(sa.text(
        "SELECT count(*) FROM key_pairs WHERE fingerprint IS NOT NULL")).scalar_one()
    if enrolled:
        raise RuntimeError(f"cannot downgrade: {enrolled} signing keys were enrolled by users, and the release "
                           "before does not know them")
    op.drop_index("uq_key_pairs_fingerprint", "key_pairs")
    op.drop_constraint("ck_key_pairs_enrolled", "key_pairs")
    op.drop_column("key_pairs", "label")
    op.drop_column("key_pairs", "fingerprint")
