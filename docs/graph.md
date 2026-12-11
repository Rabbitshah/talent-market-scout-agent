# Agent graph

Generated with `python run.py --draw`. Solid arrows are fixed edges; dotted arrows are conditional edges.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	intake(intake)
	assess_request(assess_request)
	clarify(clarify)
	plan_search(plan_search)
	review_plan(review_plan)
	fetch_agent(fetch_agent)
	tools(tools<hr/><small><em>__tools = search_jobs</em></small>)
	collect_postings(collect_postings)
	broaden_search(broaden_search)
	analyse_batch(analyse_batch)
	aggregate(aggregate)
	write_brief(write_brief)
	__end__([<p>__end__</p>]):::last
	__start__ --> intake;
	aggregate --> write_brief;
	analyse_batch --> aggregate;
	assess_request -.-> clarify;
	assess_request -.-> plan_search;
	broaden_search --> fetch_agent;
	clarify --> assess_request;
	collect_postings -.-> aggregate;
	collect_postings -.-> analyse_batch;
	collect_postings -.-> broaden_search;
	fetch_agent -.-> collect_postings;
	fetch_agent -.-> tools;
	intake --> assess_request;
	plan_search --> review_plan;
	review_plan --> fetch_agent;
	tools --> fetch_agent;
	write_brief --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
