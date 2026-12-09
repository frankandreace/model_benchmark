"""LABBench2 grader checks without the gated question set: real public files, official graders.

Usage (in the bench container): PYTHONPATH=. python verification/bio/check_labbench2_graders.py
"""
import asyncio, sys
sys.path.insert(0, ".")
from pathlib import Path
from custom_tasks import labbench2 as lb
from labbench2.cloning.rewards import cloning_reward
from labbench2.cloning.sequence_models import BioSequence

ok = True
def check(cond, msg):
    global ok
    print(("OK   " if cond else "FAIL ") + msg); ok &= bool(cond)

async def main():
    # 1. Upstream cloning simulator incl. the Go PCR binary: the repo's own correct Gibson example scores 1.
    fx = Path("/opt/labbench2/tests/cloning/fixtures/gibson_assembly")
    exp = BioSequence.from_genbank(fx / "expected_assembly.gb")
    ref = Path("/tmp/expected.fa"); ref.write_text(f">expected\n{exp.sequence}\n")
    proto = """<protocol>
gibson(
    pcr(backbone.gbk, "AAGGGTGGGCGCGCCGACCCAGCTT", "GGTGAAGGGGGCGGCCGCGGAGCCT"),
    pcr(insert.gb, "ccgcggccgcccccttcaccTTGCTCAAGCTCCCAGCG", "gggtcggcgcgcccacccttTTTAACCTTTGTTAAAAGCATCACAAATGATTTATTG")
)
</protocol>"""
    s, why = await cloning_reward(answer=proto, base_dir=fx, reference_path=ref)
    check(s == 1.0, f"correct Gibson protocol scores {s} ({why})")

    # 2. Our routing on a real cloning question (files + ground truth from the public bucket).
    qid = "0a4f4de7-0821-40d0-9bbb-2ea22670186e"
    utils, _ = lb._upstream()
    fp = utils.download_question_files(utils.GCS_BUCKET, f"cloning/{qid}")
    md = {"tag": "cloning", "id": qid, "type": "", "files_path": str(fp), "validator_params": {}}
    names = sorted(p.name for p in fp.iterdir())
    s, why = await lb._program_grade(md, "I would clone it with Gibson assembly.")
    check(s == 0.0 and "protocol tags" in why, f"answer without <protocol> scores {s} ({why})")
    wrong = f"<protocol>\ngibson({names[0]}, {names[1]})\n</protocol>"
    s, why = await lb._program_grade(md, wrong)
    check(s < 1.0, f"naive gibson of the two plasmids scores {s} ({why[:120]})")

    # 3. seqqa2 validator routing with answer extraction.
    md = {"tag": "seqqa2", "type": "gc_content", "id": "x", "files_path": None,
          "answer_regex": r"(?P<answer>[0-9.]+)", "validator_params": {"sequence": "ATGCGCGCAT"}}
    s, why = await lb._program_grade(md, "GC is <answer>60.0</answer>")
    check(s == 1.0, f"gc_content correct answer scores {s} ({why})")
    s, why = await lb._program_grade(md, "GC is <answer>40.0</answer>")
    check(s == 0.0, f"gc_content wrong answer scores {s} ({why})")
    s, why = await lb._program_grade(md, "GC is 60%")
    check(s == 0.0 and "no answer" in why, f"answer without <answer> tags scores {s} ({why})")

    # 4. Judge verdict parsing: only result == correct grants credit.
    cases = {'{"rationale": "same", "result": "correct"}': "correct",
             'ok\n{"rationale": "differs", "result": "incorrect"}': "incorrect",
             '{"rationale": "the answer is correct but", "result": "unsure"}': "unsure",
             '```json\n{"rationale": "x", "result": "Correct"}\n```': "correct",
             "The answer is correct.": None, "": None}
    for reply, want in cases.items():
        check(lb.read_result(reply) == want, f"read_result({reply[:40]!r}) = {lb.read_result(reply)!r}")

    # 5. Prompt building: text attachments pasted in, as upstream inject mode.
    from inspect_ai.solver import TaskState
    from inspect_ai.model import ChatMessageUser
    sample = lb._sample({"id": qid, "tag": "cloning", "type": "", "question": "Q?", "ideal": "",
                         "files": f"cloning/{qid}", "mode": {"inject": True}}, "inject")
    st = TaskState(model="mockllm/model", sample_id=sample.id, epoch=1, input=sample.input,
                   messages=[ChatMessageUser(content=sample.input)], metadata=dict(sample.metadata))
    st = await lb.pose_question()(st, None)
    text = st.messages[0].text
    check(all(f"## {n}" in text for n in names) and "LOCUS" in text, f"inject mode pastes {names} ({len(text):,} chars)")

asyncio.run(main())
print("\nALL OK" if ok else "\nFAILURES"); sys.exit(0 if ok else 1)
