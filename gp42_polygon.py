"""GP-42B: original synthetic 2D/graph diagnostic, no game access.

Node labels 100..207 are bookkeeping labels only. The geometry, observations,
encounters, costs and transition rules below are invented assumptions, not
a reconstruction of any game, recordings, or real navigation validation.
"""
from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass
import hashlib
import json
import platform
import re
from pathlib import Path
import random
import statistics
import time

START, TURN, TURN_END, END = 100, 161, 176, 207
SCHEMA = 1
DEV_SEEDS = tuple(range(104000,104200))  # frozen development, NOT held out
ACTIONS = {"advance", "turn", "wait", "look", "recover", "hide", "interact"}


def xy(node: int) -> tuple[int,int]:
    """Synthetic elbow, unit edges; not measured level geometry."""
    if not START <= node <= END:
        raise ValueError("outside synthetic graph")
    return min(node, TURN)-START+max(0,node-TURN_END), min(max(0,node-TURN),TURN_END-TURN)


def heading_for(node: int) -> str:
    return "N" if TURN <= node < TURN_END else "E"


@dataclass(frozen=True)
class Scenario:
    seed: int
    start: int = START
    end: int = END
    delay: int = 0            # integer observation ticks
    weak_node: int | None = TURN
    weak_offset: int = 0      # candidate offset (+/-) for one observation
    second_view: str = "correct"  # correct, repeat or missing
    obstacle_node: int | None = None
    blocked_ticks: int = 0
    encounter_node: int | None = None
    encounter_ticks: int = 0
    shelter: bool = False
    false_goal_node: int | None = None
    max_ticks: int = 500

    def __post_init__(self):
        if type(self.seed) is not int or type(self.delay) is not int or not 0<=self.delay<=3:
            raise ValueError("seed/delay")
        if not (START<=self.start<self.end<=END):
            raise ValueError("scenario interval")
        if self.second_view not in {"correct","repeat","missing"}:
            raise ValueError("second view")
        for node in (self.weak_node,self.obstacle_node,self.encounter_node,self.false_goal_node):
            if node is not None and not self.start<=node<self.end:
                raise ValueError("event outside interval")
        if self.weak_node is not None and not START<=self.weak_node+self.weak_offset<=END:
            raise ValueError("weak label outside graph")
        if not 0<=self.blocked_ticks<=10 or not 0<=self.encounter_ticks<=10 or not 1<=self.max_ticks<=1000:
            raise ValueError("bounded tick counts")
        if self.false_goal_node is not None and self.false_goal_node==self.weak_node:
            raise ValueError("separate weak and false-goal events")


def development(seed:int)->Scenario:
    """Predeclared distribution for paired development only.

    Random draws happen here, not in reset/step or policy, so both arms see
    the same exogenous node events. Timing can change exposure/delay outcomes.
    """
    r=random.Random(seed)
    weak=r.choice([TURN,TURN,TURN,165,None])
    offset=r.choice([0,0,-3,3,7]) if weak is not None else 0
    return Scenario(seed,delay=r.choice([0,0,1,2]),weak_node=weak,
                    weak_offset=offset,second_view=r.choice(["correct","correct","repeat","missing"]),
                    obstacle_node=r.choice([None,130,150]),blocked_ticks=r.choice([1,2,3]),
                    encounter_node=r.choice([None,145,171]),encounter_ticks=r.choice([2,3,4]),
                    shelter=r.choice([True,False]),false_goal_node=r.choice([None,None,None,203]))


def targeted()->tuple[Scenario,...]:
    """Separate invented witnesses, not calibrated or held-out game traces."""
    return (
        Scenario(1040010,start=161,end=176,weak_node=161,weak_offset=3,second_view="correct"),
        Scenario(1040011,start=161,end=176,weak_node=161,weak_offset=0,second_view="correct"),
        Scenario(1040012,start=161,end=176,weak_node=161,weak_offset=3,second_view="repeat"),
        Scenario(1040013,start=161,end=176,weak_node=161,weak_offset=3,second_view="missing",delay=1),
        Scenario(1040014,weak_node=None,obstacle_node=130,blocked_ticks=3,delay=2),
        Scenario(1040015,weak_node=None,encounter_node=145,encounter_ticks=4,shelter=True),
        Scenario(1040016,weak_node=None,encounter_node=145,encounter_ticks=4,shelter=False),
        Scenario(1040017,weak_node=None,false_goal_node=203),
    )


@dataclass(frozen=True)
class Observation:
    node: int | None
    source_tick: int
    quality: str              # strong, weak, missing
    view: str                 # normal, look, recover
    verification_of: int | None
    heading: str
    blocked: bool
    danger: bool
    shelter: bool
    objective_cue: bool


@dataclass(frozen=True)
class Command:
    action: str
    node: int | None = None   # intended graph node, never a keyboard command
    observed_tick: int | None = None  # weak observation token for look


@dataclass(frozen=True)
class Truth:
    node: int
    position: tuple[int,int]
    heading: str
    tick: int
    max_node: int
    blocked_ticks_left: int
    encounter_ticks_left: int
    hidden: bool
    exposure: int
    objective_confirmed: bool
    terminal: str | None


@dataclass(frozen=True)
class Step:
    observation: Observation
    truth: Truth              # metrics/debug only; policy never sees this
    events: tuple[str,...]
    done: bool


class Polygon:
    """Deterministic reset/step. Tick is virtual; no OS/input/game adapters."""

    def __init__(self,scenario:Scenario):
        self.reset(scenario)

    def reset(self,scenario:Scenario|None=None)->Observation:
        if scenario is not None:self.scenario=scenario
        s=self.scenario
        self.node=self.maximum=s.start
        # Starting precisely at a turn retains the incoming synthetic heading.
        self.heading=heading_for(s.start-1) if s.start>START else "E"
        self.tick=0
        self.blocked=self.encounter=self.exposure=0
        self.hidden=self.objective_confirmed=False
        self.terminal=None
        self.loss_node=None
        self.weak_seen=self.false_seen=False
        self.obstacle_seen=self.encounter_seen=False
        self.weak_token=None
        self.weak_label=None
        self.look_count=self.recovery_count=self.stale_commands=self.blocked_attempts=self.hide_count=0
        self.observations=deque()
        self._arrive()
        first=self._observe("normal")
        self.observations.extend([first]*(s.delay+1))
        self.current=self.observations.popleft()
        return self.current

    def truth(self)->Truth:
        return Truth(self.node,xy(self.node),self.heading,self.tick,self.maximum,
                     self.blocked,self.encounter,self.hidden,self.exposure,self.objective_confirmed,self.terminal)

    def _arrive(self):
        s=self.scenario
        if not self.obstacle_seen and self.node==s.obstacle_node:
            self.blocked=s.blocked_ticks;self.obstacle_seen=True
        if not self.encounter_seen and self.node==s.encounter_node:
            self.encounter=s.encounter_ticks;self.encounter_seen=True;self.exposure=0

    def _observe(self,view,token=None)->Observation:
        s=self.scenario
        quality="strong";label=self.node;cue=self.node==s.end
        if view=="look":
            # One independent viewpoint can disagree, repeat the error,
            # or be missing (explicit assumptions, not an oracle).
            if token!=self.weak_token:
                label=None;quality="missing";cue=False
            elif s.second_view=="repeat":
                label=self.weak_label;quality="weak";cue=label==s.end
            elif s.second_view=="missing":
                label=None;quality="missing";cue=False
        elif view in ("normal","recover"):
            if not self.weak_seen and self.node==s.weak_node:
                label=self.node+s.weak_offset;quality="weak";self.weak_seen=True
            elif not self.false_seen and self.node==s.false_goal_node:
                label=s.end;quality="weak";cue=True;self.false_seen=True
            if quality=="weak":
                self.weak_token=self.tick;self.weak_label=label
        return Observation(label,self.tick,quality,view,token,self.heading,self.blocked>0,
                           self.encounter>0,s.shelter if self.encounter>0 else False,cue)

    def _lose(self,events):
        self.terminal="route_loss";self.loss_node=self.node;events.append("route_loss")

    def step(self,command:Command)->Step:
        if self.terminal is not None:
            raise RuntimeError("episode ended; reset required")
        if not isinstance(command,Command) or command.action not in ACTIONS:
            raise ValueError("invalid abstract command")
        s=self.scenario;events=[];view="normal";token=None
        blocked_before=self.blocked>0;encounter_before=self.encounter>0
        if command.action=="look":
            # A look is valid only for the weak observation currently
            # delivered; it never exposes truth or teleports the agent.
            if (self.current.quality!="weak" or command.observed_tick!=self.current.source_tick):
                raise ValueError("look must bind current weak observation")
            self.look_count+=1;view="look";token=command.observed_tick;events.append("second_view")
        elif command.action=="recover":
            self.recovery_count+=1;view="recover";events.append("stationary_recovery")
        elif command.action=="hide":
            if self.encounter and s.shelter:
                self.hidden=True;self.hide_count+=1;events.append("hidden")
            else:events.append("hide_unavailable")
        elif command.action=="turn":
            if command.node!=self.node:
                if isinstance(command.node,int) and command.node<self.node:
                    self.stale_commands+=1;events.append("stale_command")
                else:self._lose(events)
            else:
                self.heading=heading_for(self.node);events.append("turned")
        elif command.action=="advance":
            if command.node is None or type(command.node) is not int:
                raise ValueError("advance target required")
            if command.node<=self.node:
                self.stale_commands+=1;events.append("stale_command")
            elif command.node!=self.node+1 or self.heading!=heading_for(self.node):
                self._lose(events)
            elif self.blocked:
                self.blocked_attempts+=1;events.append("blocked")
            elif self.node<s.end:
                self.node+=1;self.maximum=max(self.maximum,self.node);events.append("advanced")
                self.hidden=False
                self._arrive()
        elif command.action=="interact":
            if self.node==s.end and command.node==s.end:
                self.objective_confirmed=True;self.terminal="confirmed";events.append("synthetic_objective")
            else:
                self.terminal="false_success";events.append("false_success")
        # Virtual timers: all actions consume one tick. Encounters are
        # abstract exposure, not modeled motion or behavior of real NPCs.
        self.tick+=1
        if blocked_before and self.blocked:self.blocked-=1
        if encounter_before and self.encounter:
            if not self.hidden:self.exposure+=1
            if self.exposure>=3 and self.terminal is None:
                self.terminal="capture";events.append("capture")
            self.encounter-=1
        if not self.encounter:self.hidden=False
        if self.tick>=s.max_ticks and self.terminal is None:
            self.terminal="timeout";events.append("timeout")
        self.observations.append(self._observe(view,token))
        self.current=self.observations.popleft()
        return Step(self.current,self.truth(),tuple(events),self.terminal is not None)


class Policy:
    """Same reference policy, optional weak-candidate second-view rule."""

    def __init__(self,verify_weak:bool,end:int):
        self.verify_weak=verify_weak;self.end=end
        self.pending=None  # (first weak observation token, label)

    def act(self,o:Observation)->Command:
        # Same generic caution for both arms. No truth, hidden state or
        # scenario event knowledge passed to either policy.
        if o.danger and o.shelter:
            self.pending=None  # both arms prioritize same generic safety cue
            return Command("hide")
        if o.blocked:
            self.pending=None
            return Command("wait")
        if self.verify_weak:
            if self.pending is not None:
                token,label=self.pending
                if o.view=="look" and o.verification_of==token:
                    self.pending=None
                    if o.node!=label or o.quality=="missing":
                        return Command("recover")
                    # Matching second observation: same policy below.
                else:
                    # Wait for the delayed answer, never trust unrelated
                    # normal observations as the requested second view.
                    return Command("wait")
            elif o.quality=="weak":
                self.pending=(o.source_tick,o.node)
                return Command("look",observed_tick=o.source_tick)
        if o.node is None:return Command("wait")
        if o.objective_cue and o.node==self.end:return Command("interact",o.node)
        if o.node>=self.end:return Command("wait")
        if o.heading!=heading_for(o.node):return Command("turn",o.node)
        return Command("advance",o.node+1)


def episode(s:Scenario,verify_weak:bool,*,trace=False)->dict:
    env=Polygon(s);policy=Policy(verify_weak,s.end)
    steps=[]
    while env.terminal is None:
        before=env.current;cmd=policy.act(before);step=env.step(cmd)
        if trace:steps.append({"observation":asdict(before),"command":asdict(cmd),
                               "truth_after":asdict(step.truth),"events":step.events})
    return {"seed":s.seed,"start":s.start,"end":s.end,"ticks":env.tick,
            "terminal":env.terminal,"max_node":env.maximum,"reached_161":env.maximum>=TURN,
            "reached_176":env.maximum>=TURN_END,"reached_207":env.maximum>=END,
            "loss_node":env.loss_node,"route_loss_161_176":env.loss_node is not None and TURN<=env.loss_node<=TURN_END,
            "capture":env.terminal=="capture","encounter_reached":env.encounter_seen,"false_success":env.terminal=="false_success",
            "synthetic_objective_confirmed":env.objective_confirmed,
            "look_count":env.look_count,"recovery_count":env.recovery_count,
            "stale_commands":env.stale_commands,"blocked_attempts":env.blocked_attempts,
            "hide_count":env.hide_count,**({"trace":steps} if trace else {})}


def summary(rows:list[dict])->dict:
    n=len(rows)
    if not n:raise ValueError("empty sample")
    reached=sum(r["reached_161"] for r in rows)
    lost=sum(r["route_loss_161_176"] for r in rows)
    return {"n":n,"median_true_max_node":statistics.median(r["max_node"] for r in rows),
            "reached_161":reached,"reached_176":sum(r["reached_176"] for r in rows),
            "reached_207":sum(r["reached_207"] for r in rows),
            "conditional_route_loss_161_176_count":lost,
            "conditional_route_loss_denominator":reached,
            "conditional_route_loss_rate":lost/reached if reached else None,
            "route_losses_total":sum(r["terminal"]=="route_loss" for r in rows),
            "captures":sum(r["capture"] for r in rows),
            "encounters_reached":sum(r["encounter_reached"] for r in rows),
            "false_successes":sum(r["false_success"] for r in rows),
            "synthetic_objectives":sum(r["synthetic_objective_confirmed"] for r in rows),
            "timeouts":sum(r["terminal"]=="timeout" for r in rows),
            "total_ticks":sum(r["ticks"] for r in rows)}


def compare(scenarios:tuple[Scenario,...],*,trace=False)->dict:
    if len({s.seed for s in scenarios})!=len(scenarios):
        raise ValueError("unique fixed scenario seeds required")
    start=time.perf_counter()
    pairs=[{"scenario":asdict(s),"baseline":episode(s,False,trace=trace),
            "candidate":episode(s,True,trace=trace)} for s in scenarios]
    seconds=time.perf_counter()-start
    b=summary([p["baseline"] for p in pairs]);c=summary([p["candidate"] for p in pairs])
    changes={}
    for p in pairs:
        key=p["baseline"]["terminal"]+" -> "+p["candidate"]["terminal"]
        changes[key]=changes.get(key,0)+1
    return {"pairs":pairs,"baseline":b,"candidate":c,"paired_terminal_transitions":changes,
            "throughput":{"episodes":2*len(pairs),"seconds":seconds,
                          "episodes_per_minute":120*len(pairs)/seconds if seconds>0 else None}}


def receipt(source_revision:str|None=None)->dict:
    if source_revision is not None and not re.fullmatch(r"[a-f0-9]{40}",source_revision):
        raise ValueError("revision must be full commit SHA")
    dev=compare(tuple(development(s) for s in DEV_SEEDS))
    witness=compare(targeted(),trace=True)
    b,c=dev["baseline"],dev["candidate"]
    br,cr=b["conditional_route_loss_rate"],c["conditional_route_loss_rate"]
    dev_gate=(br is not None and cr is not None and br>0 and cr<=br/2 and
              c["reached_207"]>=b["reached_207"] and c["median_true_max_node"]>=b["median_true_max_node"] and
              c["synthetic_objectives"]>=b["synthetic_objectives"] and c["captures"]<=b["captures"] and
              c["false_successes"]<=b["false_successes"] and c["timeouts"]<=b["timeouts"])
    code=Path(__file__).read_bytes()
    scenario_bytes=json.dumps([p["scenario"] for p in dev["pairs"]],sort_keys=True,separators=(",",":")).encode()
    return {"schema":SCHEMA,"scope":"synthetic-development-only","code_sha256":hashlib.sha256(code).hexdigest(),
            "development_scenarios_sha256":hashlib.sha256(scenario_bytes).hexdigest(),
            "source_revision":source_revision,"python":platform.python_version(),"machine":platform.machine(),
            "virtual_tick_unit":"abstract tick, not seconds","development":dev,"targeted":witness,
            "gate":{"development_threshold_met":bool(dev_gate),"held_out_status":"not_received_or_evaluated",
                    "live_eligible":False,"reason":"Independent BZ #106 held-out and verified game cross-check absent; no live authorization."}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True,help="write synthetic JSON receipt")
    parser.add_argument("--revision",help="exact tested git commit SHA (optional outside CI)")
    args=parser.parse_args()
    result=receipt(args.revision)
    target=args.output;tmp=target.with_suffix(target.suffix+".tmp")
    tmp.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(target)
    print(json.dumps({k:result["development"][k] for k in ("baseline","candidate","throughput")},indent=2))
    print(json.dumps(result["gate"],indent=2))


if __name__=="__main__":
    main()
