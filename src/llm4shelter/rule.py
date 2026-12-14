"""Deterministic interpretation of supported planning fields and update operations."""
from __future__ import annotations

from copy import deepcopy
import re

ID = r"S\d{5}"
IDS = rf"{ID}(?:\s*[、,，和及与\s]\s*{ID})*"
NUMBER = r"[0-9零〇一二两三四五六七八九十百千]+"
ALIASES = {
    "time_scenario": {
        "Morning": r"(?<![A-Za-z0-9_])morning(?![A-Za-z0-9_])|早高峰|早晨|清晨|早上",
        "Evening": r"(?<![A-Za-z0-9_])evening(?![A-Za-z0-9_])|晚高峰|傍晚|黄昏",
        "Night": r"(?<![A-Za-z0-9_])night(?![A-Za-z0-9_])|夜间|深夜|午夜|夜晚",
    },
    "hazard_scenario": {
        "baseline": r"(?<![A-Za-z0-9_])baseline(?![A-Za-z0-9_])|(?<![A-Za-z0-9_])h0(?![A-Za-z0-9_])|基础|基准|不作风险剔除",
        "moderate": r"(?<![A-Za-z0-9_])moderate(?![A-Za-z0-9_])|(?<![A-Za-z0-9_])h1(?![A-Za-z0-9_])|中等|适中|排除\s*1\s*(?:至|到|[-—–~])\s*2\s*区",
        "strict": r"(?<![A-Za-z0-9_])strict(?![A-Za-z0-9_])|(?<![A-Za-z0-9_])h2(?![A-Za-z0-9_])|严格|最严|排除\s*1\s*(?:至|到|[-—–~])\s*3\s*区",
    },
}


def integer(text):
    if text.isdigit():
        return int(text)
    digits = {c:i for i,c in enumerate("零一二三四五六七八九")}
    digits.update({"〇":0,"两":2})
    total, number = 0, 0
    for character in text:
        if character in digits:
            number = digits[character]
        elif character in {"十", "百", "千"}:
            total += (number or 1) * {"十":10,"百":100,"千":1000}[character]
            number = 0
        else:
            return None
    return total + number


def named_text(text, public):
    catalogue = (public or {}).get("facility_catalogue", [])
    names = {}
    for row in catalogue:
        name, identifier = row.get("name"), row.get("id",row.get("candidate_id"))
        if name and identifier:
            names.setdefault(name,[]).append(identifier)
    for name, identifiers in sorted(names.items(),key=lambda x:-len(x[0])):
        if len(set(identifiers))==1:
            text=text.replace(name,identifiers[0])
    return re.sub(ID,lambda m:m[0].upper(),text,flags=re.I)


def parse_rule(text, current, public=None):
    c=deepcopy(current)
    for field in ("required_facility_ids","closed_facility_ids"):
        c[field]=sorted({value.upper() for value in c.get(field,[])})
    text=named_text(text,public)
    contradictory=False
    for field,mapping in ALIASES.items():
        matches=sorted((m.start(),m.end(),value) for value,pattern in mapping.items()
                       for m in re.finditer(pattern,text,re.I))
        if not matches:
            continue
        values={item[2] for item in matches}
        latest=matches[-1]
        prefix=text[:latest[0]]
        has_update=bool(re.search(r"(?:改为|调整为|切换到|切换为|更新为|改用|换成|变为)[^，,。；;]{0,12}$",prefix))
        clause_start=max([m.end() for m in re.finditer(r"[，,。；;]",prefix)]+[0])
        in_clause={value for start,_,value in matches if start>=clause_start}
        has_update=has_update or (len(in_clause)==1 and bool(re.search(r"现在|本轮|最新",prefix[clause_start:])))
        if len(values)>1 and not has_update:
            contradictory=True
        else:
            c[field]=latest[2]
    counts=[]
    patterns=[rf"(?<!更换)(?:数量|设施数|facility_count|设施总数|总数)\s*(?:[=:：为]|改为|设为|保持为)?\s*({NUMBER})",
              rf"(?:设置|设立|保持|启用|选取|规划|布设|部署|建设|安排|共设|设)\s*({NUMBER})\s*(?:处|个|座)"]
    for pattern in patterns:
        counts.extend((m.start(),integer(m[1])) for m in re.finditer(pattern,text,re.I))
    if counts:
        counts.sort()
        if len({value for _,value in counts})>1 and not re.search(r"改为|调整为|改成|本轮|最新",text):
            contradictory=True
        c["facility_count"]=counts[-1][1]
    operations=[]
    occupied=[]

    def collect(pattern,field,operation,identifiers=True):
        for match in re.finditer(pattern,text,re.I):
            if any(match.start()<end and match.end()>start for start,end in occupied):
                continue
            values=sorted(set(re.findall(ID,match[0],re.I))) if identifiers else []
            operations.append((match.start(),field,operation,values))
            occupied.append(match.span())

    for field,label in [("required_facility_ids",r"必选(?:清单|列表|要求)?|必须启用(?:清单|列表|要求)?|required_facility_ids"),
                        ("closed_facility_ids",r"停用(?:清单|列表|要求)?|暂停使用(?:清单|列表)?|关闭(?:清单|列表)?|closed_facility_ids")]:
        collect(rf"(?:清空|取消全部|撤销全部)(?:的)?\s*(?:{label})",field,"replace",False)
        collect(rf"(?:{label})\s*(?:全部取消|清空|设为空|改为空|为空|=\s*\[\s*\])",field,"replace",False)
        collect(rf"(?:{label})\s*(?:改为|替换为|设为|仅为|[=:：])\s*(?:\[\s*)?{IDS}",field,"replace")
    collect(rf"(?:撤销|取消|解除)(?:对)?\s*{IDS}\s*(?:的)?(?:停用(?:要求|限制)?|关闭(?:要求|限制)?|暂停(?:使用)?(?:要求)?)","closed_facility_ids","remove")
    collect(rf"(?:撤销停用|取消停用|解除停用|恢复使用|恢复可用|重新开放|恢复|解禁)\s*{IDS}","closed_facility_ids","remove")
    collect(rf"{IDS}\s*(?:恢复可用|恢复使用|重新开放|不再停用)","closed_facility_ids","remove")
    collect(rf"(?:撤销|取消|解除)(?:对)?\s*{IDS}\s*(?:的)?(?:必须启用(?:要求)?|必选(?:要求)?|必须保留(?:要求)?|强制启用(?:要求)?|保留要求)","required_facility_ids","remove")
    collect(rf"(?:取消必选|撤销必选|不再强制启用|不再必须保留|取消必须启用)\s*{IDS}","required_facility_ids","remove")
    collect(rf"{IDS}\s*(?:不再必选|取消必选|不再强制启用)","required_facility_ids","remove")
    collect(rf"(?:必须启用|必须保留|必须包含|指定启用|强制启用|必选|require)\s*[:：]?\s*{IDS}","required_facility_ids","add")
    collect(rf"{IDS}\s*(?:必须启用|必须保留|必须入选)","required_facility_ids","add")
    collect(rf"(?:暂停使用|停用|关闭|暂停|close)\s*[:：]?\s*{IDS}","closed_facility_ids","add")
    collect(rf"{IDS}\s*(?:暂停使用|停用|关闭)","closed_facility_ids","add")
    for _,field,operation,values in sorted(operations):
        previous=set(c[field])
        values={value.upper() for value in values}
        c[field]=sorted(values if operation=="replace" else previous-values if operation=="remove" else previous|values)
    limits=[]
    for pattern in [rf"(?:最多更换|至多更换|更换上限|更换不超过|max_replacements)\s*(?:[=:：为]|改为|设为)?\s*({NUMBER})",
                    rf"更换(?:数量)?(?:不得|不应|不能)?超过\s*({NUMBER})"]:
        limits.extend((m.start(),integer(m[1])) for m in re.finditer(pattern,text,re.I))
    limits.extend((m.start(),None) for m in re.finditer(r"取消更换上限|不限制更换|不限更换|更换数量不设上限",text))
    if limits:
        c["max_replacements"]=sorted(limits,key=lambda x:x[0])[-1][1]
    references=list(re.finditer(r"(?:参考方案|原方案|reference_plan_id)\s*(?:[=:：为]|改为|切换到)?\s*([A-Za-z][A-Za-z0-9_-]+)",text,re.I))
    if references:
        c["reference_plan_id"]=references[-1][1]
    if re.search(r"取消参考方案|清空参考方案|不再沿用原方案",text):
        c["reference_plan_id"]=None
    if re.search(r"最大化覆盖|最小化最大距离|优先覆盖率",text):
        c["objective"]="unsupported"
        contradictory=True
    contradictory=contradictory or bool(set(c["required_facility_ids"]) & set(c["closed_facility_ids"]))
    contradictory=contradictory or (c.get("facility_count") is not None and c["facility_count"]<=0)
    missing=any(c.get(field) is None for field in ("time_scenario","hazard_scenario","facility_count"))
    action="conflict" if contradictory else "clarify" if missing else "execute"
    return {"conditions":c,"action":action,"message":"条件存在冲突" if contradictory else "请补充缺少的必填条件" if missing else "请复核配置"}
