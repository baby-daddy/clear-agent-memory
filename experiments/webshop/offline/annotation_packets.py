"""Build new blinded human annotation packets from frozen, visible WebShop prefixes."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from secrets import SystemRandom
from tempfile import TemporaryDirectory


GUIDE = Path(__file__).with_name("annotation_instructions_zh.md")
SCHEMA = "webshop_human_annotation_v1"
SETTLEMENT = re.compile(r"Your\s+score\s*\(\s*min\s+0(?:\.0)?\s*,\s*max\s+1(?:\.0)?\s*\)", re.I)


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


HTML_HEAD = r'''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>轨迹片段人工标注</title><style>
:root{font-family:system-ui,-apple-system,"PingFang SC","Microsoft YaHei",sans-serif;color:#172334;background:#f3f5f8;line-height:1.6}
*{box-sizing:border-box}body{margin:0}header{padding:18px 24px;background:#153552;color:white}header h1{margin:0;font-size:23px}
header p{margin:5px 0 0}.layout{display:grid;grid-template-columns:215px minmax(0,1fr);max-width:1450px;margin:auto;gap:18px;padding:18px}
aside{position:sticky;top:12px;align-self:start;background:white;padding:14px;border-radius:10px;max-height:92vh;overflow:auto}
button,select,input,textarea{font:inherit}button{cursor:pointer;border:1px solid #b9c6d5;border-radius:7px;background:white;padding:7px 11px}button:hover{background:#e8f1fa}
.navcase{display:block;width:100%;text-align:left;margin:5px 0;font-size:14px}.navcase.current{border:2px solid #2565a8;background:#eef6ff}.navcase.complete::before{content:"✓ ";color:#12623b}
main{min-width:0}.panel{background:white;border:1px solid #dde4ed;border-radius:10px;padding:18px;margin:0 0 16px}
h2{font-size:20px;margin:0 0 12px}h3{font-size:17px;margin:15px 0 8px}.instruction{white-space:pre-wrap;overflow-wrap:anywhere;padding:14px;background:#edf4fc;border-radius:6px}
.step{border:1px solid #d4dde8;border-radius:7px;margin:10px 0;padding:13px}.tail{border-left:5px solid #3476b8;background:#fbfdff}
pre{white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:13px;background:#f5f7fa;padding:10px;margin:6px 0}
.error{border-left:3px solid #9b4c35;background:#fff7f1}.small{font-size:13px;color:#526174}.notice{color:#805100;font-size:14px}.labels label{display:block;margin:8px 0}input[type=radio],input[type=checkbox]{margin-right:7px}
textarea{display:block;width:100%;min-height:105px;padding:9px;border:1px solid #aebccc;border-radius:6px}details>summary{cursor:pointer;font-weight:600}details pre{font-family:inherit}
.toolbar{display:flex;gap:9px;flex-wrap:wrap;margin-top:12px}.validation{color:#8a300c;white-space:pre-wrap}.badge{font-weight:600;color:#174f83}.guide{max-height:430px;overflow:auto;white-space:pre-wrap}
@media(max-width:800px){.layout{grid-template-columns:1fr;padding:10px}aside{position:static;max-height:160px}.navcase{display:inline-block;width:auto;margin-right:5px}.panel{padding:13px}}
</style></head><body>
<header><h1>轨迹片段人工标注</h1><p id="packet-title"></p></header>
<div class="layout"><aside><strong id="completion"></strong><div id="case-nav"></div></aside><main>
<section class="panel"><details><summary>阅读标注规则与保存说明</summary><div id="guide" class="guide"></div></details>
<p class="small">请独立判断当前末 3 次交互。判定信息是否新增或重复前，请展开完整可见历史核对；不评价最终任务结果。</p>
<div class="toolbar"><button id="export-progress">导出已完成条目</button><button id="export-final">导出最终标注</button><button id="import-own">导入自己的进度</button><input id="import-file" type="file" accept="application/json,.json" hidden></div>
<p id="save-status" class="small" role="status"></p><p id="file-status" class="notice" role="status"></p></section>
<section id="case-panel" class="panel"></section><section class="panel"><h2>本片段判断</h2>
<p class="small">必须填写标签、至少一个末 3 步中的证据步骤和简短理由。信心可不填。</p>
<div id="label-options" class="labels"></div><label for="reason"><strong>理由（建议 1—3 句话）</strong></label><textarea id="reason" maxlength="1000" placeholder="指出哪些可见信息或动作支持你的判断，不推测隐藏结果。"></textarea>
<p><label for="confidence">信心（可选）：</label><select id="confidence"><option value="">不填写</option><option value="low">低</option><option value="medium">中</option><option value="high">高</option></select></p>
<p id="case-validation" class="validation"></p><div class="toolbar"><button id="previous">上一片段</button><button id="next">下一片段</button><button id="clear-case">清空本片段填写</button></div></section>
</main></div><script id="packet-data" type="application/json">__PACKET_DATA__</script><script>
'''


HTML_JS = r'''
"use strict";
const packet=JSON.parse(document.getElementById("packet-data").textContent);
const cases=packet.cases, caseMap=new Map(cases.map(c=>[c.case_id,c]));
const labels={productive:"productive：正常推进",implicit_stall:"implicit_stall：隐性停滞",explicit_failure:"explicit_failure：显性执行失败",uncertain:"uncertain：无法确定"};
const key="trajectory-human:"+packet.annotator_code+":"+packet.packet_hash;
let position=0, answers={}, storageAvailable=true;
const byId=id=>document.getElementById(id);
function element(tag,text,className){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(className)n.className=className;return n;}
function emptyAnswer(){return {label:"",evidence_steps:[],reason:"",confidence:"",annotated_at:null};}
function answerFor(c){if(!answers[c.case_id])answers[c.case_id]=emptyAnswer();return answers[c.case_id];}
function validRecord(c,a){
 const issues=[];
 if(!Object.prototype.hasOwnProperty.call(labels,a.label))issues.push("请选择一个标签。");
 const allSteps=new Set(c.history.map(s=>s.step));
 if(!Array.isArray(a.evidence_steps)||!a.evidence_steps.length||!a.evidence_steps.every(n=>Number.isInteger(n)&&allSteps.has(n)))issues.push("请选择有效证据步骤。");
 if(!Array.isArray(a.evidence_steps)||!a.evidence_steps.some(n=>c.tail_steps.includes(n)))issues.push("至少勾选末 3 次交互中的一个证据步骤。");
 if(typeof a.reason!=="string"||a.reason.trim().length<4)issues.push("请填写简短理由（至少 4 个字符）。");
 if(typeof a.reason==="string"&&a.reason.length>1000)issues.push("理由过长，请缩短至 1000 字符以内。");
 if(!["","low","medium","high"].includes(a.confidence||""))issues.push("信心选项无效。");
 return issues;
}
function isComplete(c){return answers[c.case_id]&&validRecord(c,answers[c.case_id]).length===0;}
function statusText(){return "已完成 "+cases.filter(isComplete).length+" / "+cases.length;}
function refreshNav(){
 byId("completion").textContent=statusText();
 const nav=byId("case-nav");nav.replaceChildren();
 cases.forEach((c,i)=>{const b=element("button",c.case_id,"navcase"+(i===position?" current":"")+(isComplete(c)?" complete":""));b.type="button";b.addEventListener("click",()=>{position=i;render();});nav.append(b);});
 const c=cases[position],a=answerFor(c);byId("case-validation").textContent=isComplete(c)?"本片段填写完整。":validRecord(c,a).join("\n");
}
function save(){
 try{localStorage.setItem(key,JSON.stringify({schema_version:packet.schema_version,packet_hash:packet.packet_hash,annotator_code:packet.annotator_code,answers,updated_at:new Date().toISOString()}));storageAvailable=true;byId("save-status").textContent="已在本浏览器自动保存："+new Date().toLocaleTimeString();}
 catch(e){storageAvailable=false;byId("save-status").textContent="浏览器未能自动保存，请及时导出已完成条目。";}
 refreshNav();
}
function change(mutator){const a=answerFor(cases[position]);mutator(a);a.annotated_at=new Date().toISOString();save();}
function evidenceBox(c,step){
 const lab=element("label");const box=document.createElement("input");box.type="checkbox";box.checked=answerFor(c).evidence_steps.includes(step.step);
 box.addEventListener("change",()=>change(a=>{const set=new Set(a.evidence_steps);if(box.checked)set.add(step.step);else set.delete(step.step);a.evidence_steps=Array.from(set).sort((x,y)=>x-y);}));
 lab.append(box,document.createTextNode("将步骤 "+step.step+" 作为证据"));return lab;
}
function stepCard(c,step,tail,allowEvidence){
 const box=element("article",undefined,"step"+(tail?" tail":""));box.append(element("strong","步骤 "+step.step));
 box.append(element("div","原始动作","small"),element("pre",step.action));
 box.append(element("div","原始观察","small"),element("pre",step.observation));
 if(step.error){box.append(element("div","原始错误文本","small"),element("pre",step.error,"error"));}
 if(allowEvidence)box.append(evidenceBox(c,step));return box;
}
function render(){
 const c=cases[position],a=answerFor(c),panel=byId("case-panel");panel.replaceChildren();
 panel.append(element("h2","片段 "+c.case_id),element("h3","任务指令"),element("div",c.instruction,"instruction"),element("h3","本次判定：末 3 次原始交互"));
 const byStep=new Map(c.history.map(s=>[s.step,s]));c.tail_steps.forEach(n=>panel.append(stepCard(c,byStep.get(n),true,true)));
 const details=element("details"),summary=element("summary","展开完整可见历史（用于查重）");details.append(summary);
 c.history.forEach(s=>details.append(stepCard(c,s,false,!c.tail_steps.includes(s.step))));panel.append(details);
 const choices=byId("label-options");choices.replaceChildren();Object.entries(labels).forEach(([value,title])=>{const lab=element("label"),radio=document.createElement("input");radio.type="radio";radio.name="judgment";radio.value=value;radio.checked=a.label===value;radio.addEventListener("change",()=>change(x=>{x.label=value;}));lab.append(radio,document.createTextNode(title));choices.append(lab);});
 byId("reason").value=a.reason||"";byId("confidence").value=a.confidence||"";
 byId("previous").disabled=position===0;byId("next").disabled=position===cases.length-1;refreshNav();
}
function exportAnswers(finalRequired){
 const completed=cases.filter(isComplete);
 if(finalRequired&&completed.length!==cases.length){byId("file-status").textContent="尚有 "+(cases.length-completed.length)+" 个片段未完成，不能导出为最终标注。可先导出已完成条目。";return;}
 const now=new Date().toISOString();
 const result={schema_version:packet.schema_version,packet_hash:packet.packet_hash,annotator_code:packet.annotator_code,exported_at:now,completion_status:completed.length===cases.length?"complete":"partial",total_cases:cases.length,completed_cases:completed.length,labels:completed.map(c=>{const a=answerFor(c);return {case_id:c.case_id,label:a.label,evidence_steps:Array.from(new Set(a.evidence_steps)).sort((x,y)=>x-y),reason:a.reason.trim(),confidence:a.confidence||null,annotated_at:a.annotated_at||now};})};
 const blob=new Blob([JSON.stringify(result,null,2)+"\n"],{type:"application/json;charset=utf-8"}),url=URL.createObjectURL(blob),link=document.createElement("a");link.href=url;link.download="annotation_"+packet.annotator_code+"_"+packet.packet_hash.slice(0,12)+"_"+now.replace(/[:.]/g,"-")+".json";document.body.append(link);link.click();link.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);
 byId("file-status").textContent="已导出 "+completed.length+" 个填写完整的条目。"+(completed.length<cases.length?"这是部分进度；未完整填写的内容仍仅保存在当前浏览器。":"这是最终标注文件，请只返回自己的文件。");
}
function importOwn(data){
 if(!data||data.schema_version!==packet.schema_version||data.packet_hash!==packet.packet_hash||data.annotator_code!==packet.annotator_code||!Array.isArray(data.labels))throw new Error("文件不属于本编号包，或格式不正确。请只导入自己的导出文件。");
 const incoming={},seen=new Set();
 data.labels.forEach(row=>{if(!row||typeof row.case_id!=="string"||seen.has(row.case_id)||!caseMap.has(row.case_id))throw new Error("包含重复或不属于本包的片段。");seen.add(row.case_id);const a={label:row.label,evidence_steps:row.evidence_steps,reason:row.reason,confidence:row.confidence||"",annotated_at:row.annotated_at||new Date().toISOString()};if(validRecord(caseMap.get(row.case_id),a).length)throw new Error("导入条目缺少有效标签、证据步骤或理由。");incoming[row.case_id]=a;});
 if(!window.confirm("将导入 "+Object.keys(incoming).length+" 个自己的条目；同编号已有填写会被导入内容替换。继续吗？"))return;
 Object.assign(answers,incoming);save();render();byId("file-status").textContent="已导入自己的 "+Object.keys(incoming).length+" 个条目。";
}
byId("packet-title").textContent="人工标注包 "+packet.annotator_code+" · "+cases.length+" 个片段 · 请独立完成";
byId("guide").textContent=packet.guide_text;
byId("reason").addEventListener("input",()=>change(a=>{a.reason=byId("reason").value;}));
byId("confidence").addEventListener("change",()=>change(a=>{a.confidence=byId("confidence").value;}));
byId("previous").addEventListener("click",()=>{if(position>0){position--;render();}});byId("next").addEventListener("click",()=>{if(position<cases.length-1){position++;render();}});
byId("clear-case").addEventListener("click",()=>{if(window.confirm("清空当前片段的填写？")){answers[cases[position].case_id]=emptyAnswer();save();render();}});
byId("export-progress").addEventListener("click",()=>exportAnswers(false));byId("export-final").addEventListener("click",()=>exportAnswers(true));
byId("import-own").addEventListener("click",()=>byId("import-file").click());
byId("import-file").addEventListener("change",async event=>{const file=event.target.files[0];if(!file)return;try{if(file.size>5*1024*1024)throw new Error("文件过大，请选择自己的标注JSON。");importOwn(JSON.parse(await file.text()));}catch(e){byId("file-status").textContent="导入失败："+(e&&e.message?e.message:"无法读取文件。");}finally{event.target.value="";}});
try{const raw=localStorage.getItem(key);if(raw){const saved=JSON.parse(raw);if(saved.packet_hash===packet.packet_hash&&saved.annotator_code===packet.annotator_code&&saved.answers&&typeof saved.answers==="object"){for(const c of cases){const a=saved.answers[c.case_id];if(a&&typeof a==="object"){answers[c.case_id]={label:typeof a.label==="string"?a.label:"",evidence_steps:Array.isArray(a.evidence_steps)?a.evidence_steps.filter(n=>Number.isInteger(n)&&c.history.some(s=>s.step===n)):[],reason:typeof a.reason==="string"?a.reason:"",confidence:["low","medium","high"].includes(a.confidence)?a.confidence:"",annotated_at:a.annotated_at||null};}}byId("save-status").textContent="已恢复本包在当前浏览器自动保存的进度。";}}}
catch(e){storageAvailable=false;byId("save-status").textContent="无法读取浏览器保存进度；可导入自己的导出文件。";}
render();
'''


def html_packet(payload):
    embedded = canonical(payload).replace('&', '\\u0026').replace('<', '\\u003c').replace('>', '\\u003e')
    embedded = embedded.replace('\u2028', '\\u2028').replace('\u2029', '\\u2029')
    return HTML_HEAD.replace('__PACKET_DATA__', embedded) + HTML_JS + '\n</script></body></html>\n'

def visible_case(source):
    session = source.get("session")
    instruction = source.get("instruction")
    if not isinstance(session, str) or not session.strip():
        raise ValueError("Expected a nonempty session ID")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Expected a visible shopping instruction")
    steps = source.get("steps")
    if not isinstance(steps, list) or not steps or type(source.get("end_step")) is not int:
        raise ValueError("Expected a frozen sequence and integer end_step")
    if steps[-1]["step"] != source["end_step"]:
        raise ValueError("Prefix must end exactly at its annotation checkpoint")

    history = []
    previous = -1
    for step in steps:
        number, action = step["step"], step["action"]
        if type(number) is not int or number <= previous or not isinstance(action, str):
            raise ValueError("Expected increasing step numbers and visible actions")
        previous = number
        state = step.get("state") or {}
        observation = step.get("observation", "")
        error = step.get("error") or ""
        if not isinstance(observation, str) or not isinstance(error, str):
            raise ValueError("Observation and error must be text")
        if (step.get("done") is True or state.get("page_type") in {"done", "end"}
                or SETTLEMENT.search(observation) or SETTLEMENT.search(state.get("observation") or "")):
            raise ValueError("A decision prefix cannot contain terminal feedback")
        key = action.strip().lower()
        if number and key != "reset" and not key.startswith("reset["):
            history.append({"step": number, "action": action, "observation": observation, "error": error})
    if len(history) < 3:
        raise ValueError("A case needs at least three non-reset interactions")
    texts = [instruction, *(s[k] for s in history for k in ("action", "observation", "error"))]
    if any(session in text for text in texts):
        raise ValueError("A private session ID occurs in visible text")
    return session, {"instruction": instruction, "history": history, "tail_steps": [s["step"] for s in history[-3:]]}


def make_packets(prefixes, output):
    cases = {}
    with prefixes.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                session, content = visible_case(json.loads(line))
                if session in cases:
                    raise ValueError("Duplicate session")
                cases[session] = content
            except (TypeError, AttributeError, ValueError, KeyError) as exc:
                raise ValueError(f"Prefix line {line_number}: {exc}") from exc
    if not 1 <= len(cases) <= 900_000:
        raise ValueError("Supply between 1 and 900,000 eligible cases")
    if output.exists():
        raise FileExistsError("Choose a new directory for both packets and their private case map")
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = SystemRandom()
    guide = GUIDE.read_text(encoding="utf-8")
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp) / "packets"
        private = staging / "private"
        private.mkdir(parents=True, mode=0o700)
        crosswalk = {}
        for rater in ("A", "B"):
            order = list(cases)
            rng.shuffle(order)
            numbers = rng.sample(range(100_000, 1_000_000), len(cases))
            mapping = {f"{rater}-{number}": session for number, session in zip(numbers, order)}
            body = {
                "schema_version": SCHEMA, "annotator_code": rater, "guide_text": guide,
                "cases": [{"case_id": key, **cases[session]} for key, session in mapping.items()],
            }
            packet_hash = hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()
            html = html_packet({**body, "packet_hash": packet_hash})
            (staging / f"annotation_{rater}.html").write_text(html, encoding="utf-8")
            crosswalk[rater] = {"packet_hash": packet_hash, "case_map": mapping}
        identity = private / "case_map.json"
        identity.write_text(json.dumps(crosswalk, indent=2) + "\n", encoding="utf-8")
        identity.chmod(0o600)
        staging.rename(output)
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefixes", type=Path, required=True, help="One private frozen prefix per JSONL line")
    parser.add_argument("--out", type=Path, required=True, help="New directory, e.g. results/annotation")
    args = parser.parse_args()
    n = make_packets(args.prefixes, args.out)
    print(f"{n} cases per rater. Give each rater only their annotation_A.html or annotation_B.html.")
    print("The coordinator keeps private/case_map.json to align returned case IDs.")


if __name__ == "__main__":
    main()
