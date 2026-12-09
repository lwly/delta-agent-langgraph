"""host 路由契约单测（M4/T10-4：projects/sessions/permission/memory/skills/runs/search）。"""

from __future__ import annotations

from pathlib import Path

import pytest

from ._helpers import make_client


async def _setup_project(client, tmp_path: Path) -> tuple[str, str]:
    """注册项目 + 建会话（返回 project_id, session_id）。"""
    response = await client.post("/api/projects", json={"root": str(tmp_path)})
    assert response.status_code == 200
    project_id = response.json()["id"]
    response = await client.post(
        f"/api/projects/{project_id}/sessions", json={"title": "契约会话", "mode": "react"}
    )
    assert response.status_code == 200
    body = response.json()
    assert body["kind"] == "chat" and body["worktree_path"] is None  # B3-6 固定补字段
    return project_id, body["id"]


async def test_project_crud_and_rename(tmp_path: Path) -> None:
    async with make_client(tmp_path) as (client, _deps):
        project_id, session_id = await _setup_project(client, tmp_path)
        listing = await client.get("/api/projects")
        assert listing.status_code == 200
        row = next(item for item in listing.json() if item["id"] == project_id)
        assert row["session_count"] == 1 and row["root_path"] == str(tmp_path.resolve())
        # 重命名
        renamed = await client.post(
            f"/api/projects/{project_id}/rename", json={"name": "新名"}
        )
        assert renamed.status_code == 200 and renamed.json()["name"] == "新名"
        # confirmName 校验
        denied = await client.request(
            "DELETE", f"/api/projects/{project_id}", json={"confirmName": "错名"}
        )
        assert denied.status_code == 400
        deleted = await client.request(
            "DELETE", f"/api/projects/{project_id}", json={"confirmName": "新名"}
        )
        assert deleted.status_code == 200 and deleted.json() == {"ok": True}
        # 级联软删：会话不可见
        gone = await client.get(f"/api/sessions/{session_id}")
        assert gone.status_code == 404


async def test_project_route_validations(tmp_path: Path) -> None:
    async with make_client(tmp_path) as (client, _deps):
        # root 必填
        assert (await client.post("/api/projects", json={})).status_code == 400
        # 未知项目 → 404
        assert (
            await client.get("/api/projects/ghost/sessions")
        ).status_code == 404
        # 非法 mode → 400
        response = await client.post(
            "/api/projects", json={"root": str(tmp_path / "p")}
        )
        project_id = response.json()["id"]
        bad_mode = await client.post(
            f"/api/projects/{project_id}/sessions", json={"mode": "nope"}
        )
        assert bad_mode.status_code == 400
        assert "非法执行模式" in bad_mode.json()["error"]


async def test_session_meta_patch_permission(tmp_path: Path) -> None:
    async with make_client(tmp_path) as (client, _deps):
        project_id, session_id = await _setup_project(client, tmp_path)
        # meta
        meta = await client.get(f"/api/sessions/{session_id}/meta")
        assert meta.status_code == 200 and meta.json()["session"]["id"] == session_id
        detail = await client.get(f"/api/sessions/{session_id}")
        assert detail.status_code == 200 and detail.json()["messages"] == []
        # patch：改名 + 切模型
        patched = await client.patch(
            f"/api/sessions/{session_id}", json={"title": "改名", "model": "gpt-x"}
        )
        assert patched.status_code == 200 and patched.json() == {"ok": True}
        meta = await client.get(f"/api/sessions/{session_id}/meta")
        assert meta.json()["session"]["title"] == "改名"
        assert meta.json()["session"]["model"] == "gpt-x"
        # 权限读取/写入
        perm = await client.get(f"/api/sessions/{session_id}/permission")
        assert perm.json() == {"mode": "default"}
        yolo_no_confirm = await client.patch(
            f"/api/sessions/{session_id}/permission", json={"mode": "yolo"}
        )
        assert yolo_no_confirm.status_code == 400  # 二次确认缺失
        yolo_ok = await client.patch(
            f"/api/sessions/{session_id}/permission",
            json={"mode": "yolo", "confirmed": True},
        )
        assert yolo_ok.status_code == 200 and yolo_ok.json() == {"ok": True, "mode": "yolo"}
        bad_mode = await client.patch(
            f"/api/sessions/{session_id}/permission", json={"mode": "chaos"}
        )
        assert bad_mode.status_code == 400
        assert (await client.get(f"/api/sessions/{session_id}/permission")).json() == {
            "mode": "yolo"
        }


async def test_messages_pagination_and_lazy_content(tmp_path: Path) -> None:
    """消息分页契约：before/after 游标 + tool 大字段懒加载端点 + 摘要化。"""
    from delta_agent_langgraph_shared import Message

    async with make_client(tmp_path) as (client, deps):
        project_id, session_id = await _setup_project(client, tmp_path)
        for index in range(8):
            await deps.service.store.append_message(
                session_id, Message(role="user", content=f"消息{index}")
            )
        await deps.service.store.append_message(
            session_id, Message(role="tool", content="巨" * 5000, tool_call_id="c1")
        )
        # 缺省：最新 5 条升序（seq 5..9），tool 行超限被摘要化
        page = (await client.get(f"/api/sessions/{session_id}/messages?limit=5")).json()
        assert [item["seq"] for item in page["messages"]] == [5, 6, 7, 8, 9]
        assert page["has_more"] is True and page["next_before"] == 5
        tool_item = page["messages"][-1]["message"]
        assert tool_item["role"] == "tool" and tool_item["contentTruncated"] is True
        assert tool_item["contentLength"] == 5000
        assert len(tool_item["content"]) < 1500
        # before 游标
        page2 = (
            await client.get(f"/api/sessions/{session_id}/messages?limit=3&before=5")
        ).json()
        assert [item["seq"] for item in page2["messages"]] == [2, 3, 4]
        # after 增量
        page3 = (
            await client.get(f"/api/sessions/{session_id}/messages?limit=2&after=8")
        ).json()
        assert [item["seq"] for item in page3["messages"]] == [9]
        # 懒加载端点：全文（不摘要化）
        lazy = await client.get(f"/api/sessions/{session_id}/messages/9/content")
        assert lazy.status_code == 200
        assert lazy.json()["message"]["content"] == "巨" * 5000
        assert (
            await client.get(f"/api/sessions/{session_id}/messages/99/content")
        ).status_code == 404
        assert (
            await client.get(f"/api/sessions/{session_id}/messages/abc/content")
        ).status_code == 400
        # 非法 limit/游标 → 回落缺省
        fallback = (
            await client.get(f"/api/sessions/{session_id}/messages?limit=xyz")
        ).json()
        assert fallback["has_more"] is False  # 全量 9 条 ≤ 50 缺省


async def test_session_delete_routes(tmp_path: Path) -> None:
    async with make_client(tmp_path) as (client, _deps):
        project_id, session_id = await _setup_project(client, tmp_path)
        soft = await client.delete(f"/api/sessions/{session_id}")
        assert soft.status_code == 200 and soft.json() == {"ok": True}
        assert (await client.get(f"/api/sessions/{session_id}")).status_code == 404
        # hard 删除 + 二次删除 → 404
        response = await client.post(
            f"/api/projects/{project_id}/sessions", json={"title": "第二个"}
        )
        session2 = response.json()["id"]
        hard = await client.delete(f"/api/sessions/{session2}?hard=true")
        assert hard.status_code == 200
        assert (await client.get(f"/api/sessions/{session2}")).status_code == 404
        assert (await client.delete(f"/api/sessions/{session2}")).status_code == 404


async def test_memory_routes_panel(tmp_path: Path) -> None:
    """记忆面板契约：保存 / 列表 / recall / batch(A5-6) / trash / restore / export。"""
    async with make_client(tmp_path) as (client, _deps):
        saved = await client.post(
            "/api/memory",
            json={"scope": "user", "content": "用户偏好中文回复", "keywords": "中文，偏好"},
        )
        assert saved.status_code == 200 and saved.json()["ok"] is True
        saved2 = await client.post(
            "/api/memory",
            json={"scope": "proj-scope", "content": "项目约定：测试先行"},
        )
        assert saved2.status_code == 200
        entry_id = saved.json()["id"]
        # 列表（scope 过滤 + usage）
        listing = (await client.get("/api/memory?scope=user")).json()
        assert listing["usage"]["count"] == 1
        assert listing["items"][0]["scope"] == "user"
        # 召回预览
        hits = (await client.get("/api/memory?q=中文")).json()["hits"]
        assert len(hits) == 1 and hits[0]["content"] == "用户偏好中文回复"
        # recall 端点（score 附带）
        recalled = (await client.post("/api/memory/recall", json={"query": "中文"})).json()
        assert recalled[0]["score"] > 1.0
        # batch：approve no-op / reject 软删 / restore 恢复（A5-6）
        approve = (await client.post(
            "/api/memory/batch", json={"action": "approve", "ids": [entry_id]}
        )).json()
        assert approve["ok"] is True
        reject = (await client.post(
            "/api/memory/batch", json={"action": "reject", "ids": [entry_id]}
        )).json()
        assert reject["ok"] is True
        trash = (await client.get("/api/memory/trash")).json()
        assert [item["id"] for item in trash] == [entry_id]
        restored = (await client.post(
            "/api/memory/batch", json={"action": "restore", "ids": [entry_id]}
        )).json()
        assert restored["ok"] is True
        assert (await client.get("/api/memory/trash")).json() == []
        # 非法 action → 400
        bad = await client.post("/api/memory/batch", json={"action": "nope", "ids": ["x"]})
        assert bad.status_code == 400
        # export
        exported = (await client.get("/api/memory/export?scope=user")).json()
        assert len(exported) == 1
        # 单条编辑 / 物理删除
        assert (
            await client.patch(f"/api/memory/{entry_id}", json={"content": "改写"})
        ).status_code == 200
        assert (
            await client.delete(f"/api/memory/{entry_id}?hard=true")
        ).json() == {"ok": True}
        assert (
            await client.post(f"/api/memory/{entry_id}/reject")
        ).json() == {"ok": False}  # 已物理删除
        # 空内容 → 400
        assert (await client.post("/api/memory", json={"content": "  "})).status_code == 400


async def test_skills_routes_layered(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Skills 面板契约：双层发现 / 写盘 / 删除 / 市场 501 降级。"""
    # conftest isolated_home 已把 HOME 指向 tmp_path/home
    (tmp_path / "home" / ".delta-lg" / "skills" / "userskill").mkdir(parents=True)
    (tmp_path / "home" / ".delta-lg" / "skills" / "userskill" / "SKILL.md").write_text(
        "---\ndescription: 用户级\n---\n用户正文", encoding="utf-8"
    )
    async with make_client(tmp_path) as (client, _deps):
        root_dir = tmp_path / "proj-root"
        root_dir.mkdir()
        project_id = (
            await client.post("/api/projects", json={"root": str(root_dir)})
        ).json()["id"]
        # 项目级覆盖同名
        (root_dir / ".delta-lg" / "skills" / "userskill").mkdir(parents=True)
        (root_dir / ".delta-lg" / "skills" / "userskill" / "SKILL.md").write_text(
            "---\ndescription: 项目级\ntriggers: 部署\ntoolsAllowlist: run_command\n---\n项目正文",
            encoding="utf-8",
        )
        listing = (await client.get("/api/skills", params={"projectId": project_id})).json()
        assert [skill["name"] for skill in listing["skills"]] == ["userskill"]
        assert listing["skills"][0]["layer"] == "project"
        # detail：分层 + shadowing
        detail = (await client.get("/api/skills/detail", params={"projectId": project_id})).json()
        merged = detail["skills"][0]
        assert merged["shadowing"] == "user"
        assert merged["triggers"] == ["部署"]
        assert merged["toolsAllowlist"] == ["run_command"]
        assert set(detail["availability"]["userskill"]) == {"user", "project"}
        assert detail["layers"]["builtin"] == []
        # 写盘（frontmatter 扩展键）→ 面板可再读
        saved = await client.post(
            "/api/skills/newskill",
            json={"scope": "project", "projectId": project_id,
                  "description": "新技能", "triggers": ["发布"], "body": "发布正文"},
        )
        assert saved.status_code == 200 and saved.json()["ok"] is True
        names = [
            skill["name"]
            for skill in (
                await client.get("/api/skills", params={"projectId": project_id})
            ).json()["skills"]
        ]
        assert "newskill" in names
        # 删除 + 校验
        assert (
            await client.delete(
                "/api/skills/newskill", params={"scope": "project", "projectId": project_id}
            )
        ).json() == {"ok": True}
        assert (
            await client.delete(
                "/api/skills/newskill", params={"scope": "project", "projectId": project_id}
            )
        ).status_code == 404
        assert (
            await client.post("/api/skills/bad name!", json={"scope": "user"})
        ).status_code == 400
        # 市场面 501 降级（B3-2：状态码必须 501，错误形状统一 {"error"}）
        hub = await client.get("/api/skill-hub")
        assert hub.status_code == 501 and hub.json() == {"error": "技能市场能力未装配"}
        market = await client.get("/api/market")
        assert market.status_code == 501 and "error" in market.json()


async def test_runs_and_search_routes(tmp_path: Path) -> None:
    """runs 切分路由 + 检索路由（runs summary/timeline 404 / search LIKE）。"""
    from delta_agent_langgraph_shared import Message

    async with make_client(tmp_path) as (client, deps):
        project_id, session_id = await _setup_project(client, tmp_path)
        for role, content in (
            ("user", "任务一的开头"), ("assistant", "过程说明"),
            ("user", "任务二的开头"),
        ):
            await deps.service.store.append_message(
                session_id, Message(role=role, content=content)
            )
        # runs summary（列表直返）
        runs = (await client.get(f"/api/sessions/{session_id}/runs")).json()
        assert [run["userPreview"] for run in runs] == ["任务一的开头", "任务二的开头"]
        assert runs[0]["afterIndex"] == 0 and runs[1]["afterIndex"] == 2
        # timeline：越界 404
        timeline = (await client.get(f"/api/sessions/{session_id}/runs/0")).json()
        assert timeline["index"] == 0 and timeline["steps"][0]["text"] == "任务一的开头"
        assert (
            await client.get(f"/api/sessions/{session_id}/runs/9")
        ).status_code == 404  # run not found
        # /api/search = 会话标题检索（SessionRow 列表）
        await client.patch(f"/api/sessions/{session_id}", json={"title": "部署流水线修复"})
        titled = (await client.get("/api/search?q=流水线")).json()
        assert len(titled) == 1 and titled[0]["id"] == session_id
        assert (await client.get("/api/search?q=不存在的标题")).json() == []
        del project_id
        # /api/search/messages = 全文检索（MessageHit DTO，LIKE 通道）
        hits = (await client.get("/api/search/messages?q=任务二")).json()
        assert len(hits) == 1 and hits[0]["sessionId"] == session_id
        assert hits[0]["messageId"] == 3 and hits[0]["via"] == "fulltext"
        assert "任务二" in hits[0]["snippet"]
        assert (await client.get("/api/search/messages?q=")).json() == []
