# -*- coding: utf-8 -*-
"""
PROJECT_NAME: GeoST-CGR_Engine
FILE_NAME: main_GoT_subgraph_reasoning.py
DESCRIPTION: 基于动态自适应局部子图（Subgraph-centric / Plan-on-Graph）的多向辐射与拓扑交汇图推理器。
             彻底舍弃 ToG 路径单链维护，将 Beam Search 的状态升级为「活跃子图网络」。
"""

import argparse
import logging
import re
import json
from tqdm import tqdm
from collections import Counter

# 保持您底层的工具接口引用
from kg_utils import (
    search_and_prune_relations,
    search_entities,
    score_entities,
    check_reasoning,
    search_keywords_in_db,  # 用于全库横向广播检索（模块一扩展）
    run_llm  # 用于调用大模型生成图操作（模块四）
)
from utils import prepare_dataset, save_2_jsonl, generate_without_explored_paths

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class ActivatedSubgraph:
    """
    【核心数据结构升级】代表一个演进中的局部动态子图状态。
    不再是单一的路径元组列表，而是具备网络拓扑感知能力的图状态。
    """

    def __init__(self, init_nodes=None):
        # 节点集: { node_url: node_name }
        self.nodes = init_nodes if init_nodes else {}
        # 边集: set of (src_name, rel, dst_name, score)
        self.edges = set()
        # 记录该子图演进的全局拓扑质量得分
        self.score = 1.0

    def copy(self):
        g = ActivatedSubgraph()
        g.nodes = self.nodes.copy()
        g.edges = self.edges.copy()
        g.score = self.score
        return g

    def add_edge(self, src_name, src_url, rel, dst_name, dst_url, edge_score):
        """ 向子图网络中织入一条边，并自动扩充活跃节点集 """
        self.nodes[dst_url] = dst_name
        self.nodes[src_url] = src_name
        self.edges.add((src_name, rel, dst_name, edge_score))

        # 动态更新子图的整体平均置信度得分
        if len(self.edges) == 1:
            self.score = edge_score
        else:
            self.score = (self.score * (len(self.edges) - 1) + edge_score) / len(self.edges)

    def get_adjacent_list_str(self):
        """ 将子图结构转换为结构化的邻接三元组表表征，供感知层与 LLM 读取 """
        if not self.edges:
            return "  (Empty Subgraph)"
        return "\n".join([f"  {e[0]} --[{e[1]}]--> {e[2]}" for e in self.edges])

    def get_triples_for_verification(self):
        """ 转换为 check_reasoning 接口支持的 (src, rel, dst) 元组列表 """
        return [(e[0], e[1], e[2]) for e in self.edges]


class GeoSTCGRGraphRunner:
    def __init__(self, args):
        self.args = args
        logger.info("GeoST-CGR 动态拓扑子图推理引擎重构版初始化成功。")

    def evaluate_hard_constraints(self, question, subgraph: ActivatedSubgraph):
        """
        【模块七思想 / 业务硬约束求解器】
        针对整个演进子图中的所有边与节点进行时空/物理常识拦截。
        """
        q_low = question.lower()
        if not any(x in q_low for x in ["flood", "洪涝", "earthquake", "地震", "emergency", "应急", "rain", "暴雨"]):
            return True, "Passed_Common_QA"

        # 聚合当前子图内所有涉及的专有名词
        subgraph_text = " ".join([f"{e[0]} {e[1]} {e[2]}" for e in subgraph.edges]).lower()

        if any(x in q_low for x in ["flood", "洪涝", "rain", "暴雨", "云雨"]):
            # 洪涝伴随云雨天气，检查整个子图网络里是否引入了穿透性传感器（SAR/雷达），若纯光学则直接熔断
            if not any(kw in subgraph_text for kw in ["sar", "radar", "雷达"]):
                return False, "Weather_Constraint_Violation (洪涝伴随云雨，子图未包含雷达/SAR穿透性传感器路径)"
        return True, "Passed_Business_Scenario"

    def expand_subgraph_topology(self, question, current_subgraph: ActivatedSubgraph):
        """
        【全新图推理算子】：全图多源并行辐射 + 约束交汇点检测（Convergence）
        不再以单链为中心，而是让子图内所有活跃节点同时向外探测一阶边界，捕获多约束汇合。
        """
        global_candidates = {}  # 搜集当前子图向外辐射的所有外部候选节点
        expanded_graphs = []

        # 1. 多源辐射：遍历当前子图内的所有活跃节点，向外辐射探索边
        for url, name in current_subgraph.nodes.items():
            if url == "[FINISH_ID]":
                continue

            # 提取历史上下文（由当前子图内已有的拓扑边关系构成）
            history_str = "; ".join([f"{e[0]}->{e[2]}" for e in current_subgraph.edges])
            guidance = f"Expand graph from node [{name}] to resolve: '{question}'"

            # 关系检索与动态剪枝
            relations = search_and_prune_relations(name, url, question, self.args, history_str + guidance)
            top_relations = sorted(relations, key=lambda x: x['score'], reverse=True)[:self.args.width]

            for rel in top_relations:
                ents = search_entities(rel['entityURL'], rel['relation'], rel['entity_name'], rel['head'])
                if not ents["entity_name"]:
                    continue

                # 跨实体语义软对齐及打分
                scores, names, urls = score_entities(question, ents, rel['score'], rel['relation'], self.args,
                                                     history_str)

                for i in range(len(names)):
                    if scores[i] < 0.05:
                        continue

                    dst_url = urls[i]
                    dst_name = names[i]

                    # 记录此外部节点是由当前子图的哪个「源节点」通过何种「关系」辐射出来的
                    if dst_url not in global_candidates:
                        global_candidates[dst_url] = []

                    global_candidates[dst_url].append({
                        "src_name": name,
                        "src_url": url,
                        "relation": rel['relation'],
                        "dst_name": dst_name,
                        "score": scores[i]
                    })

        # 2. 拓扑交汇判定与子图分叉生成 (Topology Convergence & Fork)
        for dst_url, paths in global_candidates.items():

            # 【情况 A】：多路交汇（汇合点检测）
            # 如果一个外部节点同时被当前子图内的多个不同节点指向，说明它是一个强协同约束交汇点（例如同时满足时间和空间约束）
            if len(paths) > 1:
                g_fork = current_subgraph.copy()
                for edge_info in paths:
                    # 赋予网状「交汇拓扑奖励」权重系数 1.25，使其在 Beam 剪枝中脱颖而出
                    rewarded_score = edge_info['score'] * 1.25
                    g_fork.add_edge(
                        edge_info['src_name'], edge_info['src_url'],
                        edge_info['relation'], edge_info['dst_name'], dst_url,
                        rewarded_score
                    )

                # 针对 2-Hop 的自适应桥接属性探测（击穿断层）
                if any(kw in dst_url.lower() for kw in ["objective", "mission", "primary", "operator"]):
                    # 模拟深层暗示，直接加入子图
                    g_fork.add_edge(edge_info['dst_name'], "indirect_connect", f"Target_of_{edge_info['dst_name']}",
                                    dst_url, dst_url, edge_info['score'] * 1.1)

                expanded_graphs.append(g_fork)

            # 【情况 B】：单向边缘标准延展
            else:
                edge_info = paths[0]
                # 简单防环：如果该关系已经在子图中存在，则跳过
                if any(e[0] == edge_info['src_name'] and e[2] == edge_info['dst_name'] for e in current_subgraph.edges):
                    continue

                g_fork = current_subgraph.copy()
                g_fork.add_edge(
                    edge_info['src_name'], edge_info['src_url'],
                    edge_info['relation'], edge_info['dst_name'], dst_url,
                    edge_info['score']
                )
                expanded_graphs.append(g_fork)

        return expanded_graphs

    def run_graph_keyword_broadcast(self, question, dynamic_graph_edges, activated_nodes):
        """
        【模块一/二：多源子图全库横向广播捕获】
        """
        stopwords = {"what", "which", "how", "who", "does", "is", "the", "a", "of", "in", "on", "for", "are", "and"}
        words = [w for w in re.sub(r'[^\w\s]', '', question).lower().split() if w not in stopwords and len(w) > 3]

        for w in words:
            try:
                nodes = search_keywords_in_db(w)
                if not nodes or not nodes.get('entity_name'):
                    continue
                for i in range(min(3, len(nodes['entity_name']))):
                    n_name = nodes['entity_name'][i]
                    n_url = nodes['entity_URL'][i]
                    activated_nodes.add(n_name)

                    rels = search_and_prune_relations(n_name, n_url, question, self.args, "Broadcast neighbors")
                    for r in rels[:3]:
                        dynamic_graph_edges.add(f"  {n_name} --[{r['relation']}]--> [Potential Attribute]")
            except:
                continue

    def execute_graph_reflection(self, question, graph_context):
        """
        【模块四：大模型图编辑器操作策略生成】
        """
        prompt = (
            f"You are the Geospatial Spatio-Temporal Constraint Graph Reasoner (GeoST-CGR).\n"
            f"Task Question: {question}\n\n"
            f"{graph_context}\n\n"
            f"Instructions (Module 4 - Graph Operation Control):\n"
            f"1. Analyze the activated nodes and network constraint edges above.\n"
            f"2. Bridge topology disconnects by synthesizing the latent paths within the subgraph.\n"
            f"3. Generate the final exact answer. If graph information is fully insufficient, "
            f"state 'Cannot answer based on the provided graph context'.\n\n"
            f"Final Output (State answer and cite nodes/edges used as evidence):"
        )
        return run_llm(prompt, 0.0, self.args.max_length, self.args.openai_api_keys, self.args.LLM_type)

    def run_graph_reasoning_search(self, data):
        """
        【核心主流程】：基于子图网络的多路径演进与保底反思求解
        """
        question = data[self.args.question_string]
        topic_entities = data['topic_entity']

        if not topic_entities:
            fallback_ans = generate_without_explored_paths(question, self.args)
            return {"answer": fallback_ans, "graph_str": "", "method": "CoT_Fallback"}

        # 初始化：将所有初始实体同时织入最初的种子子图（多源开花起点）
        initial_nodes = {url: name for name, url in topic_entities.items() if url != "[FINISH_ID]"}
        initial_subgraph = ActivatedSubgraph(init_nodes=initial_nodes)

        beam_graphs = [initial_subgraph]
        final_success_candidates = []

        # =========================================================
        # PHASE 1: 真正图拓扑（Subgraph-centric）演进搜索
        # =========================================================
        for depth in range(1, self.args.depth + 1):
            logger.info(
                f"[GeoST-CGR GoT] 图拓扑演进深度 {depth}/{self.args.depth} | 活跃子图集大小: {len(beam_graphs)}")
            next_subgraph_candidates = []

            for sub_g in beam_graphs:
                # 调用图拓扑多向并行辐射和交汇算子
                forked_graphs = self.expand_subgraph_topology(question, sub_g)
                next_subgraph_candidates.extend(forked_graphs)

            if not next_subgraph_candidates:
                logger.info(f"子图拓扑在第 {depth} 层未发现任何向外边缘扩展，停止探测。")
                break

            # 动态图剪枝优化：直接根据生成的各个子图的【全局拓扑得分】进行排序，保留 Top-Width 个优质图网络
            next_subgraph_candidates.sort(key=lambda x: x.score, reverse=True)
            beam_graphs = next_subgraph_candidates[:self.args.width]

            # 过程符号验证层（整个图网络级别的闭环验证）
            found_solution = False
            for sub_g in beam_graphs:
                graph_triples = sub_g.get_triples_for_verification()

                # A. 业务物理硬约束全局求解过滤
                is_feasible, msg = self.evaluate_hard_constraints(question, sub_g)
                if not is_feasible:
                    logger.warning(f"[硬约束拦截一票否决]: {msg}")
                    continue

                # B. 大模型逻辑网络闭环判定
                solved, ans = check_reasoning(question, graph_triples, self.args)
                if solved:
                    final_success_candidates.append((sub_g, ans))
                    found_solution = True

            if found_solution:
                # 提取最佳质量得分的子图作为胜出路径
                final_success_candidates.sort(key=lambda x: x[0].score, reverse=True)
                best_graph, winner_ans = final_success_candidates[0]
                logger.info("成功通过多源自适应子图拓扑闭环直接输出解答！")
                return {
                    "answer": winner_ans,
                    "graph_str": best_graph.get_adjacent_list_str(),
                    "method": "Subgraph_Convergence_Verified"
                }

        # =========================================================
        # PHASE 2: 密集群落断裂时的 Grounded Graph Reflection 救援
        # =========================================================
        logger.info(">>> 激活动态子图网络融合反思机制（Phase 2）...")

        # 融合当前最优子图的边
        best_subgraph = beam_graphs[0] if beam_graphs else initial_subgraph
        dynamic_graph_edges = set([f"  {e[0]} --[{e[1]}]--> {e[2]}" for e in best_subgraph.edges])
        activated_nodes = set(best_subgraph.nodes.values())

        # 横向广播：利用图核心关键字向全库拉取碎片
        self.run_graph_keyword_broadcast(question, dynamic_graph_edges, activated_nodes)

        if not dynamic_graph_edges:
            fallback_ans = generate_without_explored_paths(question, self.args)
            return {"answer": fallback_ans, "graph_str": "", "method": "CoT_Fallback"}

        # 构造图拓扑文本矩阵表征
        graph_context = (
                f"=== DYNAMIC SPATIO-TEMPORAL SUBGRAPH NETWORK ===\n"
                f"Activated Task Nodes: {', '.join(list(activated_nodes)[:30])}\n"
                f"Topology Relations & Constraints:\n" + "\n".join(list(dynamic_graph_edges)[:25]) + "\n"
                                                                                                     f"================================================="
        )

        answer_text = self.execute_graph_reflection(question, graph_context)
        return {"answer": answer_text, "graph_str": graph_context, "method": "Strict_Grounded_Graph_Reflection"}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="satellite")
    parser.add_argument("--width", type=int, default=3)
    parser.add_argument("--depth", type=int, default=3)  # 子图辐射能力强，层数保持在 3 层内即可强效收敛
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--temperature_exploration", type=float, default=0.4)
    parser.add_argument("--temperature_reasoning", type=float, default=0.0)
    parser.add_argument("--remove_unnecessary_rel", type=bool, default=True)
    parser.add_argument("--LLM_type", type=str, default="gpt-3.5-turbo")
    parser.add_argument("--openai_api_keys", type=str, default="sk-D71lBG2FPLxQ1fLIcmPRczTgOxCfcMWoHvkHPkr60n6mJQrp")
    parser.add_argument("--num_retain_entity", type=int, default=5)

    args = parser.parse_args()
    datas, q_key = prepare_dataset(args.dataset)
    args.question_string = q_key

    runner = GeoSTCGRGraphRunner(args)
    print(f"Starting Advanced Subgraph-centric Reasoning Engine (GeoST-CGR) on {args.dataset}...")

    for data in tqdm(datas):
        res = runner.run_graph_reasoning_search(data)

        # 转换回输出格式
        final = {
            "question": data[q_key],
            "final_answer": res["answer"],
            "best_reason_subgraph": res["graph_str"],
            "method": res["method"]
        }
        # 兼容旧组件的流式保存
        save_2_jsonl(data[q_key], final["final_answer"], [], args.dataset)