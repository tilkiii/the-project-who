"""
Live Neo4j contract integration tests.
Verifies composite constraints, duplicate violations, owner-scoped isolation, replace=True cleanup,
and strict error propagation using independent driver queries.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from who.config import settings
from who.vault.graph_store import GraphStore


def _get_live_driver_or_skip():
    require = os.getenv("WHO_REQUIRE_NEO4J", "").strip() == "1"
    uri = (os.getenv("NEO4J_URI") or settings.neo4j_uri or "").strip()
    try:
        from neo4j import GraphDatabase
        from neo4j.exceptions import ConstraintError
    except Exception as exc:
        if require:
            pytest.fail(f"neo4j driver required (WHO_REQUIRE_NEO4J=1) but unavailable: {exc}")
        pytest.skip(f"neo4j driver not installed: {exc}")

    if not uri:
        if require:
            pytest.fail("NEO4J_URI required (WHO_REQUIRE_NEO4J=1) but empty.")
        pytest.skip("NEO4J_URI not set for live Neo4j contract test.")

    try:
        driver = GraphDatabase.driver(uri, auth=(settings.neo4j_user, settings.neo4j_password))
        driver.verify_connectivity()
    except Exception as exc:
        if require:
            pytest.fail(f"Live Neo4j connection failed with WHO_REQUIRE_NEO4J=1: {exc}")
        pytest.skip(f"Live Neo4j unreachable: {exc}")

    return driver, ConstraintError


def test_neo4j_constraints_owner_isolation_and_replace_contract(tmp_path: Path):
    driver, ConstraintError = _get_live_driver_or_skip()
    db_name = os.getenv("NEO4J_DATABASE") or settings.neo4j_database
    owner_a = "ContractOwnerA"
    owner_b = "ContractOwnerB"

    store_a = GraphStore(owner_a, vault_dir=tmp_path / "vault_a", strict_backend=True)
    store_b = GraphStore(owner_b, vault_dir=tmp_path / "vault_b", strict_backend=True)
    try:
        assert store_a.connected_to_neo4j is True
        assert store_b.connected_to_neo4j is True

        with driver.session(database=db_name) as session:
            # Clean any leftover test nodes first
            session.run(
                "MATCH (e:Entity) WHERE e.target_owner IN [$oa, $ob] DETACH DELETE e",
                oa=owner_a,
                ob=owner_b,
            )

            # 1. Verify UNIQUENESS constraint on Entity(target_owner, name) or Entity(scoped_key)
            constraints = list(session.run("SHOW CONSTRAINTS YIELD type, labelsOrTypes, properties"))
            has_unique = any(
                "UNIQUENESS" in str(c["type"]).upper()
                and "Entity" in (c["labelsOrTypes"] or [])
                and (
                    list(c["properties"] or []) == ["target_owner", "name"]
                    or list(c["properties"] or []) == ["scoped_key"]
                )
                for c in constraints
            )
            assert has_unique, f"Expected Entity uniqueness constraint, found: {constraints}"

        # 2. Store overlapping node/edge names under OwnerA & OwnerB with distinct metadata
        store_a.store_graph(
            entities=[{"name": "SharedConcept", "type": "Principle", "description": "OwnerA description"}],
            relationships=[
                {"source": owner_a, "target": "SharedConcept", "relation": "ADVOCATES", "quote": "Quote from OwnerA"}
            ],
            replace=True,
        )
        store_b.store_graph(
            entities=[{"name": "SharedConcept", "type": "Principle", "description": "OwnerB description"}],
            relationships=[
                {"source": owner_b, "target": "SharedConcept", "relation": "ADVOCATES", "quote": "Quote from OwnerB"}
            ],
            replace=True,
        )
        assert store_a.last_neo4j_sync_ok is True
        assert store_b.last_neo4j_sync_ok is True

        # Idempotent re-write must not multiply nodes/relationships
        store_a.store_graph(
            entities=[{"name": "SharedConcept", "type": "Principle", "description": "OwnerA description"}],
            relationships=[
                {"source": owner_a, "target": "SharedConcept", "relation": "ADVOCATES", "quote": "Quote from OwnerA"}
            ],
            replace=False,
        )

        # 3. Verify independent driver session sees both subgraphs, uniqueness violation on A duplicate, and clean properties
        with driver.session(database=db_name) as session:
            a_nodes = list(
                session.run(
                    "MATCH (e:Entity {target_owner: $o}) RETURN e.name AS name, e.description AS desc ORDER BY name",
                    o=owner_a,
                )
            )
            b_nodes = list(
                session.run(
                    "MATCH (e:Entity {target_owner: $o}) RETURN e.name AS name, e.description AS desc ORDER BY name",
                    o=owner_b,
                )
            )
            assert "SharedConcept" in [r["name"] for r in a_nodes]
            assert {"SharedConcept": "OwnerA description"}.items() <= {(r["name"], r["desc"]) for r in a_nodes}
            assert {"SharedConcept": "OwnerB description"}.items() <= {(r["name"], r["desc"]) for r in b_nodes}

            rels_a = list(
                session.run(
                    "MATCH (s:Entity)-[r {target_owner: $o}]->(t:Entity) "
                    "RETURN s.target_owner AS so, r.target_owner AS ro, t.target_owner AS to, "
                    "type(r) AS rel_type, r.quote AS quote, r.dissonance_score AS ds",
                    o=owner_a,
                )
            )
            assert len(rels_a) == 1
            assert rels_a[0]["so"] == owner_a
            assert rels_a[0]["ro"] == owner_a
            assert rels_a[0]["to"] == owner_a
            assert rels_a[0]["ds"] is None

            # Duplicate (OwnerA, SharedConcept) must trigger ConstraintError while (OwnerB, UniqueConcept) succeeds
            with pytest.raises(ConstraintError):
                session.run(
                    "CREATE (:Entity {name: 'SharedConcept', target_owner: $oa, scoped_key: $sk})",
                    oa=owner_a,
                    sk=f"{owner_a}::SharedConcept",
                ).consume()

            b_snapshot_before = [
                (r["name"], r["desc"])
                for r in session.run(
                    "MATCH (e:Entity {target_owner: $o}) RETURN e.name AS name, e.description AS desc ORDER BY name",
                    o=owner_b,
                )
            ]

        # 4. replace=True on OwnerA swaps OwnerA completely without touching OwnerB
        store_a.store_graph(
            entities=[{"name": "NewConceptA", "type": "Concept", "description": "Fresh A node"}],
            relationships=[],
            replace=True,
        )
        with driver.session(database=db_name) as session:
            a_after = [
                r["name"]
                for r in session.run("MATCH (e:Entity {target_owner: $o}) RETURN e.name AS name", o=owner_a)
            ]
            b_snapshot_after = [
                (r["name"], r["desc"])
                for r in session.run(
                    "MATCH (e:Entity {target_owner: $o}) RETURN e.name AS name, e.description AS desc ORDER BY name",
                    o=owner_b,
                )
            ]
            assert a_after == ["NewConceptA"]
            assert b_snapshot_before == b_snapshot_after

        # Empty replace clears OwnerA while keeping OwnerB intact
        store_a.store_graph(entities=[], relationships=[], replace=True)
        with driver.session(database=db_name) as session:
            a_empty = list(session.run("MATCH (e:Entity {target_owner: $o}) RETURN e", o=owner_a))
            b_final = [
                (r["name"], r["desc"])
                for r in session.run(
                    "MATCH (e:Entity {target_owner: $o}) RETURN e.name AS name, e.description AS desc ORDER BY name",
                    o=owner_b,
                )
            ]
            assert a_empty == []
            assert b_snapshot_before == b_final
            session.run("MATCH (e:Entity) WHERE e.target_owner IN [$oa, $ob] DETACH DELETE e", oa=owner_a, ob=owner_b)
    finally:
        store_a.close()
        store_b.close()
        driver.close()
