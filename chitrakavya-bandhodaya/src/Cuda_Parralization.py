import math
import time
import statistics
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import matplotlib.font_manager as fm
import os
import unicodedata
import heapq
from collections import defaultdict
from collections import deque
import numpy as np
from numba import cuda, jit, float32, int32
import sys
from io import StringIO

# Set up Noto Sans Oriya font
font_path = "/usr/share/fonts/truetype/noto/NotoSansOriya-Regular.ttf"
try:
    if os.path.exists(font_path) and os.path.getsize(font_path) > 10240:
        fm.fontManager.addfont(font_path)
        odia_font = fm.FontProperties(fname=font_path)
        print(f"✅ Using font: {odia_font.get_name()}")
    else:
        raise ValueError("Font file missing or too small")
except Exception as e:
    print(f"⚠️ Failed to load font at {font_path}: {e}")
    print("Falling back to DejaVu Sans")
    odia_font = fm.FontProperties(family='DejaVu Sans')

plt.rcParams['font.family'] = odia_font.get_name()

# Normalize strings for comparison
def normalize_string(s):
    if isinstance(s, list):
        return [unicodedata.normalize('NFC', char) for char in s]
    return unicodedata.normalize('NFC', s)

# Debug Unicode code points
def debug_unicode(s, prefix=""):
    if isinstance(s, list):
        for i, char in enumerate(s):
            code_points = [f"U+{ord(c):04X}" for c in char]
            print(f"{prefix}[{i}] Unicode: {code_points}")
    else:
        code_points = [f"U+{ord(c):04X}" for c in s]
        print(f"{prefix} Unicode: {code_points}")
    return s

# Check for missing characters
def check_missing_chars(graph, target_string):
    graph_chars = set(normalize_string(data['char']) for data in graph.values())
    target_chars = normalize_string(target_string)
    missing = [c for c in target_chars if c not in graph_chars]
    if missing:
        print("⚠️ Missing characters in graph:", missing)
        for c in missing:
            debug_unicode(c, f"Missing char {c}")
    else:
        print("✅ All target string characters found in graph")
    return missing

# Extract jumps from log
def extract_jumps(log):
    jumps = []
    for i, entry in enumerate(log):
        if "non-sequential jump" in entry:
            jumps.append((i, entry))
    return jumps

# Original Classic DFS
def find_string_classic_dfs(graph, target_string):
    target_string = normalize_string(target_string)
    best_path = []
    max_sequential = 0

    def dfs(node, pos, path, visited, seq_count):
        nonlocal best_path, max_sequential
        if pos >= len(target_string):
            max_sequential = seq_count
            best_path = path
            return True, path, seq_count

        next_char = target_string[pos]
        unvisited_neighbors = [n for n in graph[node]['neighbors'] if n not in visited and normalize_string(graph[n]['char']) == next_char]
        unvisited_neighbors.sort(key=lambda x: int(x[1:]) if x[1:].isdigit() else float('inf'))

        for neighbor in unvisited_neighbors:
            new_visited = visited | {neighbor}
            new_path = path + [neighbor]
            result, final_path, final_seq = dfs(neighbor, pos + 1, new_path, new_visited, seq_count + 1)
            if result:
                return True, final_path, final_seq
            if final_seq > max_sequential:
                max_sequential = final_seq
                best_path = final_path

        return False, path, seq_count

    start_nodes = sorted([node for node in graph if normalize_string(graph[node]['char']) == target_string[0]],
                         key=lambda x: int(x[1:]) if x[1:].isdigit() else float('inf'))
    for start in start_nodes:
        print(f"Starting Classic DFS from {start}")
        result, path, seq_steps = dfs(start, 1, [start], {start}, 1)
        if result:
            return {
                "found": True,
                "log": [f"sequential traversal from {path[i]} ({graph[path[i]]['char']}) to {path[i+1]} ({graph[path[i+1]]['char']})"
                        for i in range(len(path)-1)],
                "path": path,
                "path_nodes": path,
                "sequential_steps": seq_steps,
                "jumps": 0
            }
    return {
        "found": False,
        "log": [],
        "path": best_path,
        "path_nodes": best_path,
        "sequential_steps": max_sequential,
        "jumps": 0
    }

# Original BFS
def find_string_bfs(graph, target_string):
    target_string = normalize_string(target_string)
    best_path = []
    max_sequential = 0

    def bfs(start_node):
        nonlocal best_path, max_sequential
        queue = deque([(start_node, 1, [start_node], {start_node}, 1, [])])
        while queue:
            node, pos, path, visited, seq_count, log = queue.popleft()
            if pos >= len(target_string):
                max_sequential = seq_count
                best_path = path
                return True, {
                    "found": True,
                    "log": log,
                    "path": path,
                    "path_nodes": path,
                    "sequential_steps": seq_count,
                    "jumps": 0
                }

            next_char = target_string[pos]
            unvisited_neighbors = [n for n in graph[node]['neighbors'] if n not in visited and normalize_string(graph[n]['char']) == next_char]
            unvisited_neighbors.sort(key=lambda x: int(x[1:]) if x[1:].isdigit() else float('inf'))

            for neighbor in unvisited_neighbors:
                new_visited = visited | {neighbor}
                new_path = path + [neighbor]
                new_log = log + [f"sequential traversal from {node} ({graph[node]['char']}) to {neighbor} ({next_char})"]
                queue.append((neighbor, pos + 1, new_path, new_visited, seq_count + 1, new_log))
                if seq_count + 1 > max_sequential:
                    max_sequential = seq_count + 1
                    best_path = new_path

        return False, {
            "found": False,
            "log": log,
            "path": path,
            "path_nodes": path,
            "sequential_steps": seq_count,
            "jumps": 0
        }

    start_nodes = sorted([node for node in graph if normalize_string(graph[node]['char']) == target_string[0]],
                         key=lambda x: int(x[1:]) if x[1:].isdigit() else float('inf'))
    if not start_nodes:
        print(f"❌ No start nodes found for first character {target_string[0]}")
        return {
            "found": False,
            "log": [],
            "path": [],
            "path_nodes": [],
            "sequential_steps": 0,
            "jumps": 0
        }

    best_result = {
        "found": False,
        "log": [],
        "path": [],
        "path_nodes": [],
        "sequential_steps": 0,
        "jumps": 0
    }

    for start in start_nodes:
        print(f"Starting BFS from {start}")
        result, current_result = bfs(start)
        if result:
            return current_result
        if current_result['sequential_steps'] > best_result['sequential_steps']:
            best_result.update(current_result)

    return best_result

# Original Custom DFS No Memo
def find_string_custom_dfs_no_memo(graph, target_string):
    target_string = normalize_string(target_string)
    char_to_nodes = defaultdict(list)
    for node in graph:
        char = normalize_string(graph[node]['char'])
        char_to_nodes[char].append(node)

    def get_undirected_neighbors(node):
        neighbors = set(graph[node]['neighbors'])
        for n in graph:
            if node in graph[n]['neighbors'] and n != node:
                neighbors.add(n)
        return list(neighbors)

    def distance(pos1, pos2):
        return math.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)

    def dfs(node, pos, path_nodes, log, visited, seq_count, jump_count):
        if pos >= len(target_string):
            return True, {
                "found": True,
                "log": log,
                "path": path_nodes,
                "path_nodes": path_nodes,
                "sequential_steps": seq_count,
                "jumps": jump_count
            }

        next_char = target_string[pos]
        current_visited = visited | {node} if node not in visited else visited
        neighbors = get_undirected_neighbors(node)
        unvisited_neighbors = [(n, distance(graph[node]['position'], graph[n]['position']))
                              for n in neighbors if normalize_string(graph[n]['char']) == next_char and n not in visited]
        visited_neighbors = [(n, distance(graph[node]['position'], graph[n]['position']))
                            for n in neighbors if normalize_string(graph[n]['char']) == next_char and n in visited]

        unvisited_neighbors.sort(key=lambda x: int(x[0][1:]) if x[0][1:].isdigit() else float('inf'))
        for neighbor, dist in unvisited_neighbors:
            new_log = log + [f"sequential traversal from {node} ({graph[node]['char']}) to {neighbor} ({next_char})"]
            new_path = path_nodes + [neighbor]
            new_visited = current_visited if neighbor == node else current_visited | {neighbor}
            result, final_result = dfs(neighbor, pos + 1, new_path, new_log, new_visited, seq_count + 1, jump_count)
            if result:
                return True, final_result

        visited_neighbors.sort(key=lambda x: int(x[0][1:]) if x[0][1:].isdigit() else float('inf'))
        for neighbor, dist in visited_neighbors:
            new_log = log + [f"sequential traversal from {node} ({graph[node]['char']}) to {neighbor} ({next_char})"]
            new_path = path_nodes + [neighbor]
            result, final_result = dfs(neighbor, pos + 1, new_path, new_log, current_visited, seq_count + 1, jump_count)
            if result:
                return True, final_result

        if next_char in char_to_nodes:
            jump_candidates = [
                (n, distance(graph[node]['position'], graph[n]['position']))
                for n in char_to_nodes[next_char]
                if n != node
            ]
            jump_candidates.sort(key=lambda x: (x[1], int(x[0][1:]) if x[0][1:].isdigit() else float('inf')))
            for next_node, dist in jump_candidates:
                new_log = log + [f"non-sequential jump from {node} ({graph[node]['char']}) to {next_node} ({next_char}) (distance: {dist:.2f})"]
                new_path = path_nodes + [next_node]
                result, final_result = dfs(next_node, pos + 1, new_path, new_log, set(), seq_count, jump_count + 1)
                if result:
                    return True, final_result

        return False, {
            "found": False,
            "log": log,
            "path": path_nodes,
            "path_nodes": path_nodes,
            "sequential_steps": seq_count,
            "jumps": jump_count
        }

    start_nodes = sorted(char_to_nodes.get(target_string[0], []), key=lambda x: int(x[1:]) if x[1:].isdigit() else float('inf'))
    if not start_nodes:
        print(f"❌ No start nodes found for first character {target_string[0]}")
        return {
            "found": False,
            "log": [],
            "path": [],
            "path_nodes": [],
            "sequential_steps": 0,
            "jumps": 0
        }

    best_result = {
        "found": False,
        "log": [],
        "path": [],
        "path_nodes": [],
        "sequential_steps": 0,
        "jumps": 0
    }

    for start_node in start_nodes:
        print(f"Starting Custom DFS No Memo from {start_node}")
        result, current_result = dfs(start_node, 1, [start_node], [], set(), 1, 0)
        if result:
            return current_result
        if current_result['sequential_steps'] > best_result['sequential_steps']:
            best_result.update(current_result)

    return best_result

# Original Custom DFS With Memo
def find_string_custom_dfs_with_memo(graph, target_string):
    target_string = normalize_string(target_string)
    char_to_nodes = defaultdict(list)
    for node in graph:
        char = normalize_string(graph[node]['char'])
        char_to_nodes[char].append(node)

    def get_undirected_neighbors(node):
        neighbors = set(graph[node]['neighbors'])
        for n in graph:
            if node in graph[n]['neighbors'] and n != node:
                neighbors.add(n)
        return list(neighbors)

    def distance(pos1, pos2):
        return math.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)

    memo = {}
    def dfs(node, pos, path_nodes, log, visited, seq_count, jump_count):
        if pos >= len(target_string):
            return True, {
                "found": True,
                "log": log,
                "path": path_nodes,
                "path_nodes": path_nodes,
                "sequential_steps": seq_count,
                "jumps": jump_count
            }

        key = (node, pos, frozenset(visited))
        if key in memo:
            return memo[key]

        next_char = target_string[pos]
        current_visited = visited | {node} if node not in visited else visited
        neighbors = get_undirected_neighbors(node)
        unvisited_neighbors = [(n, distance(graph[node]['position'], graph[n]['position']))
                              for n in neighbors if normalize_string(graph[n]['char']) == next_char and n not in visited]
        visited_neighbors = [(n, distance(graph[node]['position'], graph[n]['position']))
                            for n in neighbors if normalize_string(graph[n]['char']) == next_char and n in visited]

        unvisited_neighbors.sort(key=lambda x: int(x[0][1:]) if x[0][1:].isdigit() else float('inf'))
        for neighbor, dist in unvisited_neighbors:
            new_log = log + [f"sequential traversal from {node} ({graph[node]['char']}) to {neighbor} ({next_char})"]
            new_path = path_nodes + [neighbor]
            new_visited = current_visited if neighbor == node else current_visited | {neighbor}
            result, final_result = dfs(neighbor, pos + 1, new_path, new_log, new_visited, seq_count + 1, jump_count)
            if result:
                memo[key] = (result, final_result)
                return True, final_result

        visited_neighbors.sort(key=lambda x: int(x[0][1:]) if x[0][1:].isdigit() else float('inf'))
        for neighbor, dist in visited_neighbors:
            new_log = log + [f"sequential traversal from {node} ({graph[node]['char']}) to {neighbor} ({next_char})"]
            new_path = path_nodes + [neighbor]
            result, final_result = dfs(neighbor, pos + 1, new_path, new_log, current_visited, seq_count + 1, jump_count)
            if result:
                memo[key] = (result, final_result)
                return True, final_result

        if next_char in char_to_nodes:
            jump_candidates = [
                (n, distance(graph[node]['position'], graph[n]['position']))
                for n in char_to_nodes[next_char]
                if n != node
            ]
            jump_candidates.sort(key=lambda x: (x[1], int(x[0][1:]) if x[0][1:].isdigit() else float('inf')))
            for next_node, dist in jump_candidates:
                new_log = log + [f"non-sequential jump from {node} ({graph[node]['char']}) to {next_node} ({next_char}) (distance: {dist:.2f})"]
                new_path = path_nodes + [next_node]
                result, final_result = dfs(next_node, pos + 1, new_path, new_log, set(), seq_count, jump_count + 1)
                if result:
                    memo[key] = (result, final_result)
                    return True, final_result

        memo[key] = (False, {
            "found": False,
            "log": log,
            "path": path_nodes,
            "path_nodes": path_nodes,
            "sequential_steps": seq_count,
            "jumps": jump_count
        })
        return False, memo[key][1]

    start_nodes = sorted(char_to_nodes.get(target_string[0], []), key=lambda x: int(x[1:]) if x[1:].isdigit() else float('inf'))
    if not start_nodes:
        print(f"❌ No start nodes found for first character {target_string[0]}")
        return {
            "found": False,
            "log": [],
            "path": [],
            "path_nodes": [],
            "sequential_steps": 0,
            "jumps": 0
        }

    best_result = {
        "found": False,
        "log": [],
        "path": [],
        "path_nodes": [],
        "sequential_steps": 0,
        "jumps": 0
    }

    for start_node in start_nodes:
        print(f"Starting Custom DFS With Memo from {start_node}")
        result, current_result = dfs(start_node, 1, [start_node], [], set(), 1, 0)
        if result:
            return current_result
        if current_result['sequential_steps'] > best_result['sequential_steps']:
            best_result.update(current_result)

    return best_result

# Original Custom DFS Early Pruning
def find_string_custom_dfs_with_early_pruning(graph, target_string):
    target_string = normalize_string(target_string)
    char_to_nodes = defaultdict(list)
    for node in graph:
        char = normalize_string(graph[node]['char'])
        char_to_nodes[char].append(node)

    def get_undirected_neighbors(node):
        neighbors = set(graph[node]['neighbors'])
        for n in graph:
            if node in graph[n]['neighbors'] and n != node:
                neighbors.add(n)
        return list(neighbors)

    def distance(pos1, pos2):
        return math.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)

    def is_feasible(pos, visited):
        future_chars = set(target_string[pos:])
        graph_chars = set(normalize_string(graph[n]['char']) for n in graph)
        return all(c in graph_chars for c in future_chars)

    def dfs(node, pos, path_nodes, log, visited, seq_count, jump_count):
        if pos >= len(target_string):
            return True, {
                "found": True,
                "log": log,
                "path": path_nodes,
                "path_nodes": path_nodes,
                "sequential_steps": seq_count,
                "jumps": jump_count
            }

        if not is_feasible(pos, visited):
            return False, {
                "found": False,
                "log": log,
                "path": path_nodes,
                "path_nodes": path_nodes,
                "sequential_steps": seq_count,
                "jumps": jump_count
            }

        next_char = target_string[pos]
        current_visited = visited | {node} if node not in visited else visited
        neighbors = get_undirected_neighbors(node)
        unvisited_neighbors = [(n, distance(graph[node]['position'], graph[n]['position']))
                              for n in neighbors if normalize_string(graph[n]['char']) == next_char and n not in visited]
        visited_neighbors = [(n, distance(graph[node]['position'], graph[n]['position']))
                            for n in neighbors if normalize_string(graph[n]['char']) == next_char and n in visited]

        unvisited_neighbors.sort(key=lambda x: int(x[0][1:]) if x[0][1:].isdigit() else float('inf'))
        for neighbor, dist in unvisited_neighbors:
            new_log = log + [f"sequential traversal from {node} ({graph[node]['char']}) to {neighbor} ({next_char})"]
            new_path = path_nodes + [neighbor]
            new_visited = current_visited if neighbor == node else current_visited | {neighbor}
            result, final_result = dfs(neighbor, pos + 1, new_path, new_log, new_visited, seq_count + 1, jump_count)
            if result:
                return True, final_result

        visited_neighbors.sort(key=lambda x: int(x[0][1:]) if x[0][1:].isdigit() else float('inf'))
        for neighbor, dist in visited_neighbors:
            new_log = log + [f"sequential traversal from {node} ({graph[node]['char']}) to {neighbor} ({next_char})"]
            new_path = path_nodes + [neighbor]
            result, final_result = dfs(neighbor, pos + 1, new_path, new_log, current_visited, seq_count + 1, jump_count)
            if result:
                return True, final_result

        if next_char in char_to_nodes:
            jump_candidates = [
                (n, distance(graph[node]['position'], graph[n]['position']))
                for n in char_to_nodes[next_char]
                if n != node
            ]
            jump_candidates.sort(key=lambda x: (x[1], int(x[0][1:]) if x[0][1:].isdigit() else float('inf')))
            for next_node, dist in jump_candidates:
                new_log = log + [f"non-sequential jump from {node} ({graph[node]['char']}) to {next_node} ({next_char}) (distance: {dist:.2f})"]
                new_path = path_nodes + [next_node]
                result, final_result = dfs(next_node, pos + 1, new_path, new_log, set(), seq_count, jump_count + 1)
                if result:
                    return True, final_result

        return False, {
            "found": False,
            "log": log,
            "path": path_nodes,
            "path_nodes": path_nodes,
            "sequential_steps": seq_count,
            "jumps": jump_count
        }

    start_nodes = sorted(char_to_nodes.get(target_string[0], []), key=lambda x: int(x[1:]) if x[1:].isdigit() else float('inf'))
    if not start_nodes:
        print(f"❌ No start nodes found for first character {target_string[0]}")
        return {
            "found": False,
            "log": [],
            "path": [],
            "path_nodes": [],
            "sequential_steps": 0,
            "jumps": 0
        }

    best_result = {
        "found": False,
        "log": [],
        "path": [],
        "path_nodes": [],
        "sequential_steps": 0,
        "jumps": 0
    }

    for start_node in start_nodes:
        print(f"Starting Custom DFS Early Pruning from {start_node}")
        result, current_result = dfs(start_node, 1, [start_node], [], set(), 1, 0)
        if result:
            return current_result
        if current_result['sequential_steps'] > best_result['sequential_steps']:
            best_result.update(current_result)

    return best_result

# Original Custom DFS A* Search
def find_string_custom_dfs_with_heuristic_driven_search_astar(graph, target_string):
    target_string = normalize_string(target_string)
    char_to_nodes = defaultdict(list)
    for node in graph:
        char = normalize_string(graph[node]['char'])
        char_to_nodes[char].append(node)

    def get_undirected_neighbors(node):
        neighbors = set(graph[node]['neighbors'])
        for n in graph:
            if node in graph[n]['neighbors'] and n != node:
                neighbors.add(n)
        return list(neighbors)

    def distance(pos1, pos2):
        return math.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)

    def heuristic(node, pos):
        if pos >= len(target_string):
            return 0
        next_char = target_string[pos]
        if next_char not in char_to_nodes:
            return float('inf')
        distances = [distance(graph[node]['position'], graph[n]['position']) for n in char_to_nodes[next_char] if n != node]
        return min(distances) if distances else float('inf')

    start_nodes = sorted(char_to_nodes.get(target_string[0], []), key=lambda x: int(x[1:]) if x[1:].isdigit() else float('inf'))
    if not start_nodes:
        print(f"❌ No start nodes found for first character {target_string[0]}")
        return {
            "found": False,
            "log": [],
            "path": [],
            "path_nodes": [],
            "sequential_steps": 0,
            "jumps": 0,
            "total_distance": float('inf')
        }

    best_result = {
        "found": False,
        "log": [],
        "path": [],
        "path_nodes": [],
        "sequential_steps": 0,
        "jumps": 0,
        "total_distance": float('inf')
    }

    for start_node in start_nodes:
        print(f"Starting A* from {start_node}")
        pq = [(heuristic(start_node, 1), 0, start_node, 1, [start_node], [], set(), 1, 0)]
        visited_states = set()

        while pq:
            f_score, g_score, node, pos, path_nodes, log, visited, seq_count, jump_count = heapq.heappop(pq)
            if pos >= len(target_string):
                total_distance = g_score
                if total_distance < best_result['total_distance']:
                    best_result.update({
                        "found": True,
                        "log": log,
                        "path": path_nodes,
                        "path_nodes": path_nodes,
                        "sequential_steps": seq_count,
                        "jumps": jump_count,
                        "total_distance": total_distance
                    })
                continue

            state = (node, pos, frozenset(visited))
            if state in visited_states:
                continue
            visited_states.add(state)

            next_char = target_string[pos]
            current_visited = visited | {node} if node not in visited else visited
            neighbors = get_undirected_neighbors(node)
            unvisited_neighbors = [(n, distance(graph[node]['position'], graph[n]['position']))
                                  for n in neighbors if normalize_string(graph[n]['char']) == next_char and n not in visited]
            visited_neighbors = [(n, distance(graph[node]['position'], graph[n]['position']))
                                for n in neighbors if normalize_string(graph[n]['char']) == next_char and n in visited]

            unvisited_neighbors.sort(key=lambda x: x[1])
            for neighbor, dist in unvisited_neighbors:
                new_log = log + [f"sequential traversal from {node} ({graph[node]['char']}) to {neighbor} ({next_char})"]
                new_path = path_nodes + [neighbor]
                new_visited = current_visited if neighbor == node else current_visited | {neighbor}
                new_seq_count = seq_count + 1
                new_g_score = g_score + dist
                h_score = heuristic(neighbor, pos + 1)
                heapq.heappush(pq, (new_g_score + h_score, new_g_score, neighbor, pos + 1, new_path, new_log, new_visited, new_seq_count, jump_count))

            visited_neighbors.sort(key=lambda x: x[1])
            for neighbor, dist in visited_neighbors:
                new_log = log + [f"sequential traversal from {node} ({graph[node]['char']}) to {neighbor} ({next_char})"]
                new_path = path_nodes + [neighbor]
                new_seq_count = seq_count + 1
                new_g_score = g_score + dist
                h_score = heuristic(neighbor, pos + 1)
                heapq.heappush(pq, (new_g_score + h_score, new_g_score, neighbor, pos + 1, new_path, new_log, current_visited, new_seq_count, jump_count))

            if next_char in char_to_nodes and not unvisited_neighbors:
                jump_candidates = [
                    (n, distance(graph[node]['position'], graph[n]['position']))
                    for n in char_to_nodes[next_char]
                    if n != node
                ]
                jump_candidates.sort(key=lambda x: x[1])
                for next_node, dist in jump_candidates:
                    new_log = log + [f"non-sequential jump from {node} ({graph[node]['char']}) to {next_node} ({next_char}) (distance: {dist:.2f})"]
                    new_path = path_nodes + [next_node]
                    new_jump_count = jump_count + 1
                    new_g_score = g_score + dist
                    h_score = heuristic(next_node, pos + 1)
                    heapq.heappush(pq, (new_g_score + h_score, new_g_score, next_node, pos + 1, new_path, new_log, set(), seq_count, new_jump_count))

    return best_result

# CUDA kernel for neighbor search
@cuda.jit
def find_matching_neighbors_cuda(neighbors, neighbor_chars, target_char, result):
    idx = cuda.grid(1)
    if idx < len(neighbors):
        neighbor = neighbors[idx]
        if neighbor_chars[neighbor] == target_char:
            result[idx] = 1
        else:
            result[idx] = 0

# CUDA kernel for distance calculations
@cuda.jit
def compute_distances_cuda(pos1, positions, distances):
    idx = cuda.grid(1)
    if idx < len(positions):
        pos2 = positions[idx]
        distances[idx] = math.sqrt((pos1[0] - pos2[0])**2 + (pos1[1] - pos2[1])**2)

# Helper to prepare data for CUDA
def prepare_cuda_data(graph, nodes, node_ids, target_char):
    neighbors = []
    neighbor_chars = []
    for node in nodes:
        for neighbor in graph[node]['neighbors']:
            neighbors.append(node_ids.index(neighbor))
            neighbor_chars.append(ord(normalize_string(graph[neighbor]['char'])[0]))
    neighbors = np.array(neighbors, dtype=np.int32)
    neighbor_chars = np.array(neighbor_chars, dtype=np.int32)
    target_char_code = ord(target_char[0]) if isinstance(target_char, str) else ord(target_char)
    return neighbors, neighbor_chars, target_char_code

# CUDA Classic DFS
def find_string_classic_dfs_cuda(graph, target_string):
    target_string = normalize_string(target_string)
    best_path = []
    max_sequential = 0
    nodes = list(graph.keys())
    node_ids = list(graph.keys())

    def dfs(node, pos, path, visited, seq_count):
        nonlocal best_path, max_sequential
        if pos >= len(target_string):
            max_sequential = seq_count
            best_path = path
            return True, path, seq_count

        next_char = target_string[pos]
        neighbors, neighbor_chars, target_char_code = prepare_cuda_data(graph, [node], node_ids, next_char)
        d_neighbors = cuda.to_device(neighbors)
        d_neighbor_chars = cuda.to_device(neighbor_chars)
        d_result = cuda.device_array(len(neighbors), dtype=np.int32)

        threads_per_block = 256
        blocks_per_grid = (len(neighbors) + (threads_per_block - 1)) // threads_per_block
        find_matching_neighbors_cuda[blocks_per_grid, threads_per_block](d_neighbors, d_neighbor_chars, target_char_code, d_result)

        result = d_result.copy_to_host()
        unvisited_neighbors = [node_ids[neighbors[i]] for i in range(len(neighbors)) if result[i] == 1 and node_ids[neighbors[i]] not in visited]
        unvisited_neighbors.sort(key=lambda x: int(x[1:]) if x[1:].isdigit() else float('inf'))

        for neighbor in unvisited_neighbors:
            new_visited = visited | {neighbor}
            new_path = path + [neighbor]
            result, final_path, final_seq = dfs(neighbor, pos + 1, new_path, new_visited, seq_count + 1)
            if result:
                return True, final_path, final_seq
            if final_seq > max_sequential:
                max_sequential = final_seq
                best_path = final_path

        return False, path, seq_count

    start_nodes = sorted([node for node in graph if normalize_string(graph[node]['char']) == target_string[0]],
                         key=lambda x: int(x[1:]) if x[1:].isdigit() else float('inf'))
    for start in start_nodes:
        print(f"Starting CUDA DFS from {start}")
        result, path, seq_steps = dfs(start, 1, [start], {start}, 1)
        if result:
            return {
                "found": True,
                "log": [f"sequential traversal from {path[i]} ({graph[path[i]]['char']}) to {path[i+1]} ({graph[path[i+1]]['char']})"
                        for i in range(len(path)-1)],
                "path": path,
                "path_nodes": path,
                "sequential_steps": seq_steps,
                "jumps": 0
            }
    return {
        "found": False,
        "log": [],
        "path": best_path,
        "path_nodes": best_path,
        "sequential_steps": max_sequential,
        "jumps": 0
    }

# CUDA BFS
def find_string_bfs_cuda(graph, target_string):
    target_string = normalize_string(target_string)
    best_path = []
    max_sequential = 0
    nodes = list(graph.keys())
    node_ids = list(graph.keys())

    def bfs(start_node):
        nonlocal best_path, max_sequential
        queue = deque([(start_node, 1, [start_node], {start_node}, 1, [])])
        while queue:
            node, pos, path, visited, seq_count, log = queue.popleft()
            if pos >= len(target_string):
                max_sequential = seq_count
                best_path = path
                return True, {
                    "found": True,
                    "log": log,
                    "path": path,
                    "path_nodes": path,
                    "sequential_steps": seq_count,
                    "jumps": 0
                }

            next_char = target_string[pos]
            neighbors, neighbor_chars, target_char_code = prepare_cuda_data(graph, [node], node_ids, next_char)
            d_neighbors = cuda.to_device(neighbors)
            d_neighbor_chars = cuda.to_device(neighbor_chars)
            d_result = cuda.device_array(len(neighbors), dtype=np.int32)

            threads_per_block = 256
            blocks_per_grid = (len(neighbors) + (threads_per_block - 1)) // threads_per_block
            find_matching_neighbors_cuda[blocks_per_grid, threads_per_block](d_neighbors, d_neighbor_chars, target_char_code, d_result)

            result = d_result.copy_to_host()
            unvisited_neighbors = [node_ids[neighbors[i]] for i in range(len(neighbors)) if result[i] == 1 and node_ids[neighbors[i]] not in visited]
            unvisited_neighbors.sort(key=lambda x: int(x[1:]) if x[1:].isdigit() else float('inf'))

            for neighbor in unvisited_neighbors:
                new_visited = visited | {neighbor}
                new_path = path + [neighbor]
                new_log = log + [f"sequential traversal from {node} ({graph[node]['char']}) to {neighbor} ({next_char})"]
                queue.append((neighbor, pos + 1, new_path, new_visited, seq_count + 1, new_log))
                if seq_count + 1 > max_sequential:
                    max_sequential = seq_count + 1
                    best_path = new_path

        return False, {
            "found": False,
            "log": log,
            "path": path,
            "path_nodes": path,
            "sequential_steps": seq_count,
            "jumps": 0
        }

    start_nodes = sorted([node for node in graph if normalize_string(graph[node]['char']) == target_string[0]],
                         key=lambda x: int(x[1:]) if x[1:].isdigit() else float('inf'))
    if not start_nodes:
        print(f"❌ No start nodes found for first character {target_string[0]}")
        return {
            "found": False,
            "log": [],
            "path": [],
            "path_nodes": [],
            "sequential_steps": 0,
            "jumps": 0
        }

    best_result = {
        "found": False,
        "log": [],
        "path": [],
        "path_nodes": [],
        "sequential_steps": 0,
        "jumps": 0
    }

    for start in start_nodes:
        print(f"Starting CUDA BFS from {start}")
        result, current_result = bfs(start)
        if result:
            return current_result
        if current_result['sequential_steps'] > best_result['sequential_steps']:
            best_result.update(current_result)

    return best_result

# CUDA Custom DFS No Memo
def find_string_custom_dfs_no_memo_cuda(graph, target_string):
    target_string = normalize_string(target_string)
    nodes = list(graph.keys())
    node_ids = list(graph.keys())

    distance_table = {node: {} for node in nodes}
    for node1 in nodes:
        pos1 = np.array(graph[node1]['position'], dtype=np.float32)
        positions = np.array([graph[node2]['position'] for node2 in nodes if node2 != node1], dtype=np.float32)
        d_pos1 = cuda.to_device(pos1)
        d_positions = cuda.to_device(positions)
        d_distances = cuda.device_array(len(positions), dtype=np.float32)
        threads_per_block = 256
        blocks_per_grid = (len(positions) + (threads_per_block - 1)) // threads_per_block
        compute_distances_cuda[blocks_per_grid, threads_per_block](d_pos1, d_positions, d_distances)
        distances = d_distances.copy_to_host()
        for i, node2 in enumerate([n for n in nodes if n != node1]):
            distance_table[node1][node2] = distances[i]

    char_to_nodes = defaultdict(list)
    for node in nodes:
        char = normalize_string(graph[node]['char'])
        char_to_nodes[char].append(node)

    def get_undirected_neighbors(node):
        neighbors = set(graph[node]['neighbors'])
        for n in nodes:
            if node in graph[n]['neighbors'] and n != node:
                neighbors.add(n)
        return list(neighbors)

    def dfs(node, pos, path_nodes, log, visited, seq_count, jump_count):
        if pos >= len(target_string):
            return True, {
                "found": True,
                "log": log,
                "path": path_nodes,
                "path_nodes": path_nodes,
                "sequential_steps": seq_count,
                "jumps": jump_count
            }

        next_char = target_string[pos]
        current_visited = visited | {node} if node not in visited else visited
        neighbors = get_undirected_neighbors(node)

        neighbors, neighbor_chars, target_char_code = prepare_cuda_data(graph, [node], node_ids, next_char)
        d_neighbors = cuda.to_device(neighbors)
        d_neighbor_chars = cuda.to_device(neighbor_chars)
        d_result = cuda.device_array(len(neighbors), dtype=np.int32)

        threads_per_block = 256
        blocks_per_grid = (len(neighbors) + (threads_per_block - 1)) // threads_per_block
        find_matching_neighbors_cuda[blocks_per_grid, threads_per_block](d_neighbors, d_neighbor_chars, target_char_code, d_result)

        result = d_result.copy_to_host()
        unvisited_neighbors = [(node_ids[neighbors[i]], distance_table[node].get(node_ids[neighbors[i]], float('inf')))
                              for i in range(len(neighbors)) if result[i] == 1 and node_ids[neighbors[i]] not in visited]
        visited_neighbors = [(node_ids[neighbors[i]], distance_table[node].get(node_ids[neighbors[i]], float('inf')))
                            for i in range(len(neighbors)) if result[i] == 1 and node_ids[neighbors[i]] in visited]

        unvisited_neighbors.sort(key=lambda x: int(x[0][1:]) if x[0][1:].isdigit() else float('inf'))
        for neighbor, dist in unvisited_neighbors:
            new_log = log + [f"sequential traversal from {node} ({graph[node]['char']}) to {neighbor} ({next_char})"]
            new_path = path_nodes + [neighbor]
            new_visited = current_visited if neighbor == node else current_visited | {neighbor}
            result, final_result = dfs(neighbor, pos + 1, new_path, new_log, new_visited, seq_count + 1, jump_count)
            if result:
                return True, final_result

        visited_neighbors.sort(key=lambda x: int(x[0][1:]) if x[0][1:].isdigit() else float('inf'))
        for neighbor, dist in visited_neighbors:
            new_log = log + [f"sequential traversal from {node} ({graph[node]['char']}) to {neighbor} ({next_char})"]
            new_path = path_nodes + [neighbor]
            result, final_result = dfs(neighbor, pos + 1, new_path, new_log, current_visited, seq_count + 1, jump_count)
            if result:
                return True, final_result

        if next_char in char_to_nodes:
            jump_candidates = [
                (n, distance_table[node].get(n, float('inf')))
                for n in char_to_nodes[next_char]
                if n != node
            ]
            jump_candidates.sort(key=lambda x: (x[1], int(x[0][1:]) if x[0][1:].isdigit() else float('inf')))
            for next_node, dist in jump_candidates:
                new_log = log + [f"non-sequential jump from {node} ({graph[node]['char']}) to {next_node} ({next_char}) (distance: {dist:.2f})"]
                new_path = path_nodes + [next_node]
                result, final_result = dfs(next_node, pos + 1, new_path, new_log, set(), seq_count, jump_count + 1)
                if result:
                    return True, final_result

        return False, {
            "found": False,
            "log": log,
            "path": path_nodes,
            "path_nodes": path_nodes,
            "sequential_steps": seq_count,
            "jumps": jump_count
        }

    start_nodes = sorted(char_to_nodes.get(target_string[0], []), key=lambda x: int(x[1:]) if x[1:].isdigit() else float('inf'))
    if not start_nodes:
        print(f"❌ No start nodes found for first character {target_string[0]}")
        return {
            "found": False,
            "log": [],
            "path": [],
            "path_nodes": [],
            "sequential_steps": 0,
            "jumps": 0
        }

    best_result = {
        "found": False,
        "log": [],
        "path": [],
        "path_nodes": [],
        "sequential_steps": 0,
        "jumps": 0
    }

    for start_node in start_nodes:
        print(f"Starting CUDA DFS No Memo from {start_node}")
        result, current_result = dfs(start_node, 1, [start_node], [], set(), 1, 0)
        if result:
            return current_result
        if current_result['sequential_steps'] > best_result['sequential_steps']:
            best_result.update(current_result)

    return best_result

# CUDA Custom DFS With Memo
def find_string_custom_dfs_with_memo_cuda(graph, target_string):
    target_string = normalize_string(target_string)
    nodes = list(graph.keys())
    node_ids = list(graph.keys())

    distance_table = {node: {} for node in nodes}
    for node1 in nodes:
        pos1 = np.array(graph[node1]['position'], dtype=np.float32)
        positions = np.array([graph[node2]['position'] for node2 in nodes if node2 != node1], dtype=np.float32)
        d_pos1 = cuda.to_device(pos1)
        d_positions = cuda.to_device(positions)
        d_distances = cuda.device_array(len(positions), dtype=np.float32)
        threads_per_block = 256
        blocks_per_grid = (len(positions) + (threads_per_block - 1)) // threads_per_block
        compute_distances_cuda[blocks_per_grid, threads_per_block](d_pos1, d_positions, d_distances)
        distances = d_distances.copy_to_host()
        for i, node2 in enumerate([n for n in nodes if n != node1]):
            distance_table[node1][node2] = distances[i]

    char_to_nodes = defaultdict(list)
    for node in nodes:
        char = normalize_string(graph[node]['char'])
        char_to_nodes[char].append(node)

    def get_undirected_neighbors(node):
        neighbors = set(graph[node]['neighbors'])
        for n in nodes:
            if node in graph[n]['neighbors'] and n != node:
                neighbors.add(n)
        return list(neighbors)

    memo = {}
    def dfs(node, pos, path_nodes, log, visited, seq_count, jump_count):
        if pos >= len(target_string):
            return True, {
                "found": True,
                "log": log,
                "path": path_nodes,
                "path_nodes": path_nodes,
                "sequential_steps": seq_count,
                "jumps": jump_count
            }

        key = (node, pos, frozenset(visited))
        if key in memo:
            return memo[key]

        next_char = target_string[pos]
        current_visited = visited | {node} if node not in visited else visited
        neighbors = get_undirected_neighbors(node)

        neighbors, neighbor_chars, target_char_code = prepare_cuda_data(graph, [node], node_ids, next_char)
        d_neighbors = cuda.to_device(neighbors)
        d_neighbor_chars = cuda.to_device(neighbor_chars)
        d_result = cuda.device_array(len(neighbors), dtype=np.int32)

        threads_per_block = 256
        blocks_per_grid = (len(neighbors) + (threads_per_block - 1)) // threads_per_block
        find_matching_neighbors_cuda[blocks_per_grid, threads_per_block](d_neighbors, d_neighbor_chars, target_char_code, d_result)

        result = d_result.copy_to_host()
        unvisited_neighbors = [(node_ids[neighbors[i]], distance_table[node].get(node_ids[neighbors[i]], float('inf')))
                              for i in range(len(neighbors)) if result[i] == 1 and node_ids[neighbors[i]] not in visited]
        visited_neighbors = [(node_ids[neighbors[i]], distance_table[node].get(node_ids[neighbors[i]], float('inf')))
                            for i in range(len(neighbors)) if result[i] == 1 and node_ids[neighbors[i]] in visited]

        unvisited_neighbors.sort(key=lambda x: int(x[0][1:]) if x[0][1:].isdigit() else float('inf'))
        for neighbor, dist in unvisited_neighbors:
            new_log = log + [f"sequential traversal from {node} ({graph[node]['char']}) to {neighbor} ({next_char})"]
            new_path = path_nodes + [neighbor]
            new_visited = current_visited if neighbor == node else current_visited | {neighbor}
            result, final_result = dfs(neighbor, pos + 1, new_path, new_log, new_visited, seq_count + 1, jump_count)
            if result:
                memo[key] = (result, final_result)
                return True, final_result

        visited_neighbors.sort(key=lambda x: int(x[0][1:]) if x[0][1:].isdigit() else float('inf'))
        for neighbor, dist in visited_neighbors:
            new_log = log + [f"sequential traversal from {node} ({graph[node]['char']}) to {neighbor} ({next_char})"]
            new_path = path_nodes + [neighbor]
            result, final_result = dfs(neighbor, pos + 1, new_path, new_log, current_visited, seq_count + 1, jump_count)
            if result:
                memo[key] = (result, final_result)
                return True, final_result

        if next_char in char_to_nodes:
            jump_candidates = [
                (n, distance_table[node].get(n, float('inf')))
                for n in char_to_nodes[next_char]
                if n != node
            ]
            jump_candidates.sort(key=lambda x: (x[1], int(x[0][1:]) if x[0][1:].isdigit() else float('inf')))
            for next_node, dist in jump_candidates:
                new_log = log + [f"non-sequential jump from {node} ({graph[node]['char']}) to {next_node} ({next_char}) (distance: {dist:.2f})"]
                new_path = path_nodes + [next_node]
                result, final_result = dfs(next_node, pos + 1, new_path, new_log, set(), seq_count, jump_count + 1)
                if result:
                    memo[key] = (result, final_result)
                    return True, final_result

        memo[key] = (False, {
            "found": False,
            "log": log,
            "path": path_nodes,
            "path_nodes": path_nodes,
            "sequential_steps": seq_count,
            "jumps": jump_count
        })
        return False, memo[key][1]

    start_nodes = sorted(char_to_nodes.get(target_string[0], []), key=lambda x: int(x[1:]) if x[1:].isdigit() else float('inf'))
    if not start_nodes:
        print(f"❌ No start nodes found for first character {target_string[0]}")
        return {
            "found": False,
            "log": [],
            "path": [],
            "path_nodes": [],
            "sequential_steps": 0,
            "jumps": 0
        }

    best_result = {
        "found": False,
        "log": [],
        "path": [],
        "path_nodes": [],
        "sequential_steps": 0,
        "jumps": 0
    }

    for start_node in start_nodes:
        print(f"Starting CUDA DFS With Memo from {start_node}")
        result, current_result = dfs(start_node, 1, [start_node], [], set(), 1, 0)
        if result:
            return current_result
        if current_result['sequential_steps'] > best_result['sequential_steps']:
            best_result.update(current_result)

    return best_result

# CUDA Custom DFS Early Pruning
def find_string_custom_dfs_with_early_pruning_cuda(graph, target_string):
    target_string = normalize_string(target_string)
    nodes = list(graph.keys())
    node_ids = list(graph.keys())

    distance_table = {node: {} for node in nodes}
    for node1 in nodes:
        pos1 = np.array(graph[node1]['position'], dtype=np.float32)
        positions = np.array([graph[node2]['position'] for node2 in nodes if node2 != node1], dtype=np.float32)
        d_pos1 = cuda.to_device(pos1)
        d_positions = cuda.to_device(positions)
        d_distances = cuda.device_array(len(positions), dtype=np.float32)
        threads_per_block = 256
        blocks_per_grid = (len(positions) + (threads_per_block - 1)) // threads_per_block
        compute_distances_cuda[blocks_per_grid, threads_per_block](d_pos1, d_positions, d_distances)
        distances = d_distances.copy_to_host()
        for i, node2 in enumerate([n for n in nodes if n != node1]):
            distance_table[node1][node2] = distances[i]

    char_to_nodes = defaultdict(list)
    for node in nodes:
        char = normalize_string(graph[node]['char'])
        char_to_nodes[char].append(node)

    def get_undirected_neighbors(node):
        neighbors = set(graph[node]['neighbors'])
        for n in nodes:
            if node in graph[n]['neighbors'] and n != node:
                neighbors.add(n)
        return list(neighbors)

    def is_feasible(pos, visited):
        future_chars = set(target_string[pos:])
        graph_chars = set(normalize_string(graph[n]['char']) for n in nodes)
        return all(c in graph_chars for c in future_chars)

    def dfs(node, pos, path_nodes, log, visited, seq_count, jump_count):
        if pos >= len(target_string):
            return True, {
                "found": True,
                "log": log,
                "path": path_nodes,
                "path_nodes": path_nodes,
                "sequential_steps": seq_count,
                "jumps": jump_count
            }

        if not is_feasible(pos, visited):
            return False, {
                "found": False,
                "log": log,
                "path": path_nodes,
                "path_nodes": path_nodes,
                "sequential_steps": seq_count,
                "jumps": jump_count
            }

        next_char = target_string[pos]
        current_visited = visited | {node} if node not in visited else visited
        neighbors = get_undirected_neighbors(node)

        neighbors, neighbor_chars, target_char_code = prepare_cuda_data(graph, [node], node_ids, next_char)
        d_neighbors = cuda.to_device(neighbors)
        d_neighbor_chars = cuda.to_device(neighbor_chars)
        d_result = cuda.device_array(len(neighbors), dtype=np.int32)

        threads_per_block = 256
        blocks_per_grid = (len(neighbors) + (threads_per_block - 1)) // threads_per_block
        find_matching_neighbors_cuda[blocks_per_grid, threads_per_block](d_neighbors, d_neighbor_chars, target_char_code, d_result)

        result = d_result.copy_to_host()
        unvisited_neighbors = [(node_ids[neighbors[i]], distance_table[node].get(node_ids[neighbors[i]], float('inf')))
                              for i in range(len(neighbors)) if result[i] == 1 and node_ids[neighbors[i]] not in visited]
        visited_neighbors = [(node_ids[neighbors[i]], distance_table[node].get(node_ids[neighbors[i]], float('inf')))
                            for i in range(len(neighbors)) if result[i] == 1 and node_ids[neighbors[i]] in visited]

        unvisited_neighbors.sort(key=lambda x: int(x[0][1:]) if x[0][1:].isdigit() else float('inf'))
        for neighbor, dist in unvisited_neighbors:
            new_log = log + [f"sequential traversal from {node} ({graph[node]['char']}) to {neighbor} ({next_char})"]
            new_path = path_nodes + [neighbor]
            new_visited = current_visited if neighbor == node else current_visited | {neighbor}
            result, final_result = dfs(neighbor, pos + 1, new_path, new_log, new_visited, seq_count + 1, jump_count)
            if result:
                return True, final_result

        visited_neighbors.sort(key=lambda x: int(x[0][1:]) if x[0][1:].isdigit() else float('inf'))
        for neighbor, dist in visited_neighbors:
            new_log = log + [f"sequential traversal from {node} ({graph[node]['char']}) to {neighbor} ({next_char})"]
            new_path = path_nodes + [neighbor]
            result, final_result = dfs(neighbor, pos + 1, new_path, new_log, current_visited, seq_count + 1, jump_count)
            if result:
                return True, final_result

        if next_char in char_to_nodes:
            jump_candidates = [
                (n, distance_table[node].get(n, float('inf')))
                for n in char_to_nodes[next_char]
                if n != node
            ]
            jump_candidates.sort(key=lambda x: (x[1], int(x[0][1:]) if x[0][1:].isdigit() else float('inf')))
            for next_node, dist in jump_candidates:
                new_log = log + [f"non-sequential jump from {node} ({graph[node]['char']}) to {next_node} ({next_char}) (distance: {dist:.2f})"]
                new_path = path_nodes + [next_node]
                result, final_result = dfs(next_node, pos + 1, new_path, new_log, set(), seq_count, jump_count + 1)
                if result:
                    return True, final_result

        return False, {
            "found": False,
            "log": log,
            "path": path_nodes,
            "path_nodes": path_nodes,
            "sequential_steps": seq_count,
            "jumps": jump_count
        }

    start_nodes = sorted(char_to_nodes.get(target_string[0], []), key=lambda x: int(x[1:]) if x[1:].isdigit() else float('inf'))
    if not start_nodes:
        print(f"❌ No start nodes found for first character {target_string[0]}")
        return {
            "found": False,
            "log": [],
            "path": [],
            "path_nodes": [],
            "sequential_steps": 0,
            "jumps": 0
        }

    best_result = {
        "found": False,
        "log": [],
        "path": [],
        "path_nodes": [],
        "sequential_steps": 0,
        "jumps": 0
    }

    for start_node in start_nodes:
        print(f"Starting CUDA DFS Early Pruning from {start_node}")
        result, current_result = dfs(start_node, 1, [start_node], [], set(), 1, 0)
        if result:
            return current_result
        if current_result['sequential_steps'] > best_result['sequential_steps']:
            best_result.update(current_result)

    return best_result

# CUDA Custom DFS A* Search
def find_string_custom_dfs_with_heuristic_driven_search_astar_cuda(graph, target_string):
    target_string = normalize_string(target_string)
    nodes = list(graph.keys())
    node_ids = list(graph.keys())

    distance_table = {node: {} for node in nodes}
    for node1 in nodes:
        pos1 = np.array(graph[node1]['position'], dtype=np.float32)
        positions = np.array([graph[node2]['position'] for node2 in nodes if node2 != node1], dtype=np.float32)
        d_pos1 = cuda.to_device(pos1)
        d_positions = cuda.to_device(positions)
        d_distances = cuda.device_array(len(positions), dtype=np.float32)
        threads_per_block = 256
        blocks_per_grid = (len(positions) + (threads_per_block - 1)) // threads_per_block
        compute_distances_cuda[blocks_per_grid, threads_per_block](d_pos1, d_positions, d_distances)
        distances = d_distances.copy_to_host()
        for i, node2 in enumerate([n for n in nodes if n != node1]):
            distance_table[node1][node2] = distances[i]

    char_to_nodes = defaultdict(list)
    for node in nodes:
        char = normalize_string(graph[node]['char'])
        char_to_nodes[char].append(node)

    def get_undirected_neighbors(node):
        neighbors = set(graph[node]['neighbors'])
        for n in nodes:
            if node in graph[n]['neighbors'] and n != node:
                neighbors.add(n)
        return list(neighbors)

    def heuristic(node, pos):
        if pos >= len(target_string):
            return 0
        next_char = target_string[pos]
        if next_char not in char_to_nodes:
            return float('inf')
        distances = [distance_table[node].get(n, float('inf')) for n in char_to_nodes[next_char] if n != node]
        return min(distances) if distances else float('inf')

    start_nodes = sorted(char_to_nodes.get(target_string[0], []), key=lambda x: int(x[1:]) if x[1:].isdigit() else float('inf'))
    if not start_nodes:
        print(f"❌ No start nodes found for first character {target_string[0]}")
        return {
            "found": False,
            "log": [],
            "path": [],
            "path_nodes": [],
            "sequential_steps": 0,
            "jumps": 0,
            "total_distance": float('inf')
        }

    best_result = {
        "found": False,
        "log": [],
        "path": [],
        "path_nodes": [],
        "sequential_steps": 0,
        "jumps": 0,
        "total_distance": float('inf')
    }

    for start_node in start_nodes:
        print(f"Starting CUDA A* from {start_node}")
        pq = [(heuristic(start_node, 1), 0, start_node, 1, [start_node], [], set(), 1, 0)]
        visited_states = set()

        while pq:
            f_score, g_score, node, pos, path_nodes, log, visited, seq_count, jump_count = heapq.heappop(pq)
            if pos >= len(target_string):
                total_distance = g_score
                if total_distance < best_result['total_distance']:
                    best_result.update({
                        "found": True,
                        "log": log,
                        "path": path_nodes,
                        "path_nodes": path_nodes,
                        "sequential_steps": seq_count,
                        "jumps": jump_count,
                        "total_distance": total_distance
                    })
                continue

            state = (node, pos, frozenset(visited))
            if state in visited_states:
                continue
            visited_states.add(state)

            next_char = target_string[pos]
            current_visited = visited | {node} if node not in visited else visited
            neighbors = get_undirected_neighbors(node)

            neighbors, neighbor_chars, target_char_code = prepare_cuda_data(graph, [node], node_ids, next_char)
            d_neighbors = cuda.to_device(neighbors)
            d_neighbor_chars = cuda.to_device(neighbor_chars)
            d_result = cuda.device_array(len(neighbors), dtype=np.int32)

            threads_per_block = 256
            blocks_per_grid = (len(neighbors) + (threads_per_block - 1)) // threads_per_block
            find_matching_neighbors_cuda[blocks_per_grid, threads_per_block](d_neighbors, d_neighbor_chars, target_char_code, d_result)

            result = d_result.copy_to_host()
            unvisited_neighbors = [(node_ids[neighbors[i]], distance_table[node].get(node_ids[neighbors[i]], float('inf')))
                                  for i in range(len(neighbors)) if result[i] == 1 and node_ids[neighbors[i]] not in visited]
            visited_neighbors = [(node_ids[neighbors[i]], distance_table[node].get(node_ids[neighbors[i]], float('inf')))
                                for i in range(len(neighbors)) if result[i] == 1 and node_ids[neighbors[i]] in visited]

            unvisited_neighbors.sort(key=lambda x: x[1])
            for neighbor, dist in unvisited_neighbors:
                new_log = log + [f"sequential traversal from {node} ({graph[node]['char']}) to {neighbor} ({next_char})"]
                new_path = path_nodes + [neighbor]
                new_visited = current_visited if neighbor == node else current_visited | {neighbor}
                new_seq_count = seq_count + 1
                new_g_score = g_score + dist
                h_score = heuristic(neighbor, pos + 1)
                heapq.heappush(pq, (new_g_score + h_score, new_g_score, neighbor, pos + 1, new_path, new_log, new_visited, new_seq_count, jump_count))

            visited_neighbors.sort(key=lambda x: x[1])
            for neighbor, dist in visited_neighbors:
                new_log = log + [f"sequential traversal from {node} ({graph[node]['char']}) to {neighbor} ({next_char})"]
                new_path = path_nodes + [neighbor]
                new_seq_count = seq_count + 1
                new_g_score = g_score + dist
                h_score = heuristic(neighbor, pos + 1)
                heapq.heappush(pq, (new_g_score + h_score, new_g_score, neighbor, pos + 1, new_path, new_log, current_visited, new_seq_count, jump_count))

            if next_char in char_to_nodes and not unvisited_neighbors:
                jump_candidates = [
                    (n, distance_table[node].get(n, float('inf')))
                    for n in char_to_nodes[next_char]
                    if n != node
                ]
                jump_candidates.sort(key=lambda x: x[1])
                for next_node, dist in jump_candidates:
                    new_log = log + [f"non-sequential jump from {node} ({graph[node]['char']}) to {next_node} ({next_char}) (distance: {dist:.2f})"]
                    new_path = path_nodes + [next_node]
                    new_jump_count = jump_count + 1
                    new_g_score = g_score + dist
                    h_score = heuristic(next_node, pos + 1)
                    heapq.heappush(pq, (new_g_score + h_score, new_g_score, next_node, pos + 1, new_path, new_log, set(), seq_count, new_jump_count))

    return best_result

# Plotting functions
def plot_empty_graph(graph, title="Empty Graph"):
    fig, ax = plt.subplots(figsize=(10, 10))
    for node, data in graph.items():
        x, y = data['position']
        ax.scatter(x, y, color='blue', s=100)
        ax.text(x + 0.2, y + 0.2, f"{node} ({data['char']})", fontsize=10, fontproperties=odia_font)
    drawn_edges = set()
    for node, data in graph.items():
        for neighbor in data['neighbors']:
            if neighbor != node:
                edge = tuple(sorted([node, neighbor]))
                if edge not in drawn_edges:
                    drawn_edges.add(edge)
                    start_pos = data['position']
                    end_pos = graph[neighbor]['position']
                    ax.plot([start_pos[0], end_pos[0]], [start_pos[1], end_pos[1]], color='blue', linestyle='-', lw=1.0)
    x_coords = [data['position'][0] for data in graph.values()]
    y_coords = [data['position'][1] for data in graph.values()]
    ax.set_xlim(min(x_coords) - 1, max(x_coords) + 1)
    ax.set_ylim(min(y_coords) - 1, max(y_coords) + 1)
    ax.set_title(title, fontproperties=odia_font)
    ax.set_xlabel('X', fontproperties=odia_font)
    ax.set_ylabel('Y', fontproperties=odia_font)
    ax.grid(True)
    plt.show()

def plot_traversal(graph, target_string, path_nodes, log, title):
    display_string = ''.join(target_string)
    fig, ax = plt.subplots(figsize=(12, 12))
    for node, data in graph.items():
        x, y = data['position']
        ax.scatter(x, y, color='blue', s=100)
        ax.text(x + 0.2, y + 0.2, f"{node} ({data['char']})", fontsize=10, fontproperties=odia_font)
    drawn_edges = set()
    for node, data in graph.items():
        for neighbor in data['neighbors']:
            if neighbor != node:
                edge = tuple(sorted([node, neighbor]))
                if edge not in drawn_edges:
                    drawn_edges.add(edge)
                    start_pos = data['position']
                    end_pos = graph[neighbor]['position']
                    ax.plot([start_pos[0], end_pos[0]], [start_pos[1], end_pos[1]], color='blue', linestyle='-', lw=1.0)
    jumps = extract_jumps(log)
    print(f"\nJumps for {title}:")
    for i, jump in jumps:
        print(f"Jump {i+1}: {jump}")
    if path_nodes:
        path_display = [f"{node} ({graph[node]['char']})" for node in path_nodes]
        print(f"Traversal path ({title}): {' -> '.join(path_display)}")
        print("Log:")
        for entry in log:
            print(entry)
        edge_count = {}
        for i in range(len(path_nodes) - 1):
            start_node = path_nodes[i]
            end_node = path_nodes[i + 1]
            start_pos = graph[start_node]['position']
            end_pos = graph[end_node]['position']
            edge = (start_node, end_node)
            edge_count[edge] = edge_count.get(edge, 0) + 1
            is_sequential = end_node in graph[start_node]['neighbors']
            linestyle = '-' if is_sequential else '--'
            if start_pos == end_pos:
                circle = Circle(start_pos, 0.3, color='red', fill=False, linestyle='dashed', lw=2)
                ax.add_patch(circle)
            else:
                ax.plot([start_pos[0], end_pos[0]], [start_pos[1], end_pos[1]], color='red', linestyle=linestyle, lw=2.0, zorder=10)
                if not is_sequential:
                    mid_x = (start_pos[0] + end_pos[0]) / 2
                    mid_y = (start_pos[1] + end_pos[1]) / 2
                    ax.text(mid_x, mid_y, f"J{i+1}", color='black', fontsize=8, ha='center', va='center', bbox=dict(facecolor='white', alpha=0.8))
    x_coords = [data['position'][0] for data in graph.values()]
    y_coords = [data['position'][1] for data in graph.values()]
    ax.set_xlim(min(x_coords) - 1, max(x_coords) + 1)
    ax.set_ylim(min(y_coords) - 1, max(y_coords) + 1)
    ax.set_title(f"{title}: Traversal of '{display_string[:20]}...'", fontproperties=odia_font)
    ax.set_xlabel('X', fontproperties=odia_font)
    ax.set_ylabel('Y', fontproperties=odia_font)
    ax.grid(True)
    plt.show()


# Define target string (unchanged)
target_string = [normalize_string('ର'), normalize_string('ହୁ'), normalize_string('ଚି'), normalize_string('ତ୍ତ'),
                 normalize_string('ଅ'), normalize_string('ନ'), normalize_string('ବ'), normalize_string('ର'),
                 normalize_string('ତେ'), normalize_string('ହ'), normalize_string('ରି'), normalize_string('ହ'),
                 normalize_string('ର'), normalize_string('ଚ'), normalize_string('ର'), normalize_string('ଣେ'),
                 normalize_string('ପ୍ର'), normalize_string('ଭୁ'), normalize_string('ଧ'), normalize_string('ରା'),
                 normalize_string('ଧ'), normalize_string('ର'), normalize_string('ଧ'), normalize_string('ର'),
                 normalize_string('ଣେ'), normalize_string('ଦ'), normalize_string('କ୍ଷ'), normalize_string('ଶା'),
                 normalize_string('ର'), normalize_string('ଙ୍ଗ'), normalize_string('ପା'), normalize_string('ଣେ'),
                 normalize_string('ପୌ'), normalize_string('ଲ'), normalize_string('ସ୍ତ୍ୟ'), normalize_string('ର'),
                 normalize_string('ସୁ'), normalize_string('ଖ'), normalize_string('ଦେ'), normalize_string('ବା'),
                 normalize_string('ରେ'), normalize_string('ସ'), normalize_string('ର'), normalize_string('ସ'),
                 normalize_string('ରେ'), normalize_string('ବା'), normalize_string('ରେ'), normalize_string('କ'),
                 normalize_string('ସେ'), normalize_string('କ'), normalize_string('ନ'), normalize_string('କ'),
                 normalize_string('ପୁ'), normalize_string('ର'), normalize_string('ବି'), normalize_string('ଳ'),
                 normalize_string('ସେ'), normalize_string('ପ୍ର'), normalize_string('କ'), normalize_string('ଟି'),
                 normalize_string('ତ'), normalize_string('ତ୍ରି'), normalize_string('ଲୋ'), normalize_string('କ')]

# Define graph (unchanged)
graph = {
    'N0': {'char': normalize_string('ର'), 'neighbors': ['N0', 'N1', 'N6', 'N7', 'N12', 'N13', 'N18', 'N19', 'N24', 'N25', 'N30', 'N31', 'N36'], 'position': (165, 301)},
    'N1': {'char': normalize_string('ହୁ'), 'neighbors': ['N1', 'N0', 'N2', 'N6', 'N36'], 'position': (139, 266)},
    'N2': {'char': normalize_string('ଚି'), 'neighbors': ['N2', 'N1', 'N3', 'N5', 'N35'], 'position': (119, 239)},
    'N3': {'char': normalize_string('ତ୍ତ'), 'neighbors': ['N3', 'N2', 'N4', 'N34'], 'position': (103, 219)},
    'N4': {'char': normalize_string('ଅ'), 'neighbors': ['N4', 'N3', 'N5', 'N9'], 'position': (66, 262)},
    'N5': {'char': normalize_string('ନ'), 'neighbors': ['N5', 'N4', 'N6', 'N8', 'N2'], 'position': (94, 272)},
    'N6': {'char': normalize_string('ବ'), 'neighbors': ['N6', 'N0', 'N5', 'N1', 'N7'], 'position': (123, 283)},
    'N7': {'char': normalize_string('ତେ'), 'neighbors': ['N7', 'N0', 'N6', 'N8', 'N12'], 'position': (120, 301)},
    'N8': {'char': normalize_string('ହ'), 'neighbors': ['N8', 'N7', 'N9', 'N5', 'N11'], 'position': (89, 308)},
    'N9': {'char': normalize_string('ରି'), 'neighbors': ['N9', 'N8', 'N4', 'N10'], 'position': (60, 314)},
    'N10': {'char': normalize_string('ହ'), 'neighbors': ['N10', 'N9', 'N11', 'N15'], 'position': (84, 370)},
    'N11': {'char': normalize_string('ର'), 'neighbors': ['N11', 'N8', 'N10', 'N12', 'N14'], 'position': (102, 347)},
    'N12': {'char': normalize_string('ଚ'), 'neighbors': ['N12', 'N0', 'N11', 'N7', 'N13'], 'position': (126, 329)},
    'N13': {'char': normalize_string('ଣେ'), 'neighbors': ['N13', 'N0', 'N12', 'N14'], 'position': (145, 347)},
    'N14': {'char': normalize_string('ପ୍ର'), 'neighbors': ['N14', 'N13', 'N15', 'N11', 'N17'], 'position': (140, 372)},
    'N15': {'char': normalize_string('ଭୁ'), 'neighbors': ['N15', 'N14', 'N10', 'N16'], 'position': (128, 406)},
    'N16': {'char': normalize_string('ଧ'), 'neighbors': ['N16', 'N15', 'N21', 'N17'], 'position': (180, 407)},
    'N17': {'char': normalize_string('ରା'), 'neighbors': ['N17', 'N16', 'N18', 'N14', 'N20'], 'position': (176, 373)},
    'N18': {'char': normalize_string('ଧ'), 'neighbors': ['N18', 'N0', 'N17', 'N13', 'N19'], 'position': (170, 350)},
    'N19': {'char': normalize_string('ଧ'), 'neighbors': ['N19', 'N0', 'N18', 'N20', 'N24'], 'position': (194, 338)},
    'N20': {'char': normalize_string('ର'), 'neighbors': ['N20', 'N17', 'N19', 'N21', 'N23'], 'position': (212, 360)},
    'N21': {'char': normalize_string('ଣେ'), 'neighbors': ['N21', 'N19', 'N20', 'N22'], 'position': (226, 380)},
    'N22': {'char': normalize_string('ଦ'), 'neighbors': ['N22', 'N21', 'N23', 'N27'], 'position': (268, 332)},
    'N23': {'char': normalize_string('କ୍ଷ'), 'neighbors': ['N23', 'N22', 'N20', 'N24', 'N26'], 'position': (236, 325)},
    'N24': {'char': normalize_string('ଶା'), 'neighbors': ['N24', 'N0', 'N19', 'N25', 'N23'], 'position': (207, 316)},
    'N25': {'char': normalize_string('ଙ୍ଗ'), 'neighbors': ['N25', 'N0', 'N26', 'N30', 'N24'], 'position': (209, 293)},
    'N26': {'char': normalize_string('ପା'), 'neighbors': ['N26', 'N23', 'N29', 'N27', 'N25'], 'position': (238, 288)},
    'N27': {'char': normalize_string('ଣେ'), 'neighbors': ['N27', 'N28', 'N22', 'N26'], 'position': (271, 287)},
    'N28': {'char': normalize_string('ପୌ'), 'neighbors': ['N28', 'N27', 'N33', 'N29'], 'position': (250, 240)},
    'N29': {'char': normalize_string('ଲ'), 'neighbors': ['N29', 'N28', 'N30', 'N26', 'N32'], 'position': (220, 258)},
    'N30': {'char': normalize_string('ସ୍ତ୍ୟ'), 'neighbors': ['N30', 'N0', 'N25', 'N31', 'N29'], 'position': (200, 270)},
    'N31': {'char': normalize_string('ସୁ'), 'neighbors': ['N31', 'N0', 'N30', 'N36', 'N32'], 'position': (184, 258)},
    'N32': {'char': normalize_string('ଖ'), 'neighbors': ['N32', 'N29', 'N31', 'N33', 'N35'], 'position': (190, 232)},
    'N33': {'char': normalize_string('ଦେ'), 'neighbors': ['N33', 'N28', 'N32', 'N34'], 'position': (203, 199)},
    'N34': {'char': normalize_string('ବା'), 'neighbors': ['N34', 'N35', 'N33', 'N3'], 'position': (148, 196)},
    'N35': {'char': normalize_string('ରେ'), 'neighbors': ['N35', 'N32', 'N34', 'N2', 'N36'], 'position': (154, 228)},
    'N36': {'char': normalize_string('ସ'), 'neighbors': ['N36', 'N0', 'N31', 'N1', 'N31'], 'position': (160, 260)},
    'N37': {'char': normalize_string('କ'), 'neighbors': ['N37', 'N38', 'N39', 'N40'], 'position': (146, 98)},
    'N38': {'char': normalize_string('ସେ'), 'neighbors': ['N38', 'N37'], 'position': (142, 58)},
    'N39': {'char': normalize_string('ନ'), 'neighbors': ['N39', 'N37'], 'position': (84, 98)},
    'N40': {'char': normalize_string('ପୁ'), 'neighbors': ['N40', 'N37', 'N41'], 'position': (191, 98)},
    'N41': {'char': normalize_string('ର'), 'neighbors': ['N41', 'N40', 'N42'], 'position': (226, 98)},
    'N42': {'char': normalize_string('ବି'), 'neighbors': ['N42', 'N41', 'N43'], 'position': (262, 98)},
    'N43': {'char': normalize_string('ଳ'), 'neighbors': ['N43', 'N42', 'N44'], 'position': (299, 98)},
    'N44': {'char': normalize_string('ସେ'), 'neighbors': ['N44', 'N43', 'N45'], 'position': (330, 98)},
    'N45': {'char': normalize_string('ପ୍ର'), 'neighbors': ['N45', 'N44', 'N46'], 'position': (362, 98)},
    'N46': {'char': normalize_string('କ'), 'neighbors': ['N46', 'N45', 'N47'], 'position': (394, 98)},
    'N47': {'char': normalize_string('ଟି'), 'neighbors': ['N47', 'N46', 'N48'], 'position': (420, 98)},
    'N48': {'char': normalize_string('ତ'), 'neighbors': ['N48', 'N47', 'N49'], 'position': (455, 98)},
    'N49': {'char': normalize_string('ତ୍ରି'), 'neighbors': ['N49', 'N48', 'N50'], 'position': (481, 98)},
    'N50': {'char': normalize_string('ଲୋ'), 'neighbors': ['N50', 'N51', 'N49'], 'position': (514, 98)},
    'N51': {'char': normalize_string('କ'), 'neighbors': ['N51', 'N50'], 'position': (554, 98)},
}

# Check for missing characters
check_missing_chars(graph, target_string)

# Label all nodes
print("\nGraph Node Labeling:")
for node, data in sorted(graph.items()):
    print(f"Node {node}: char={data['char']}, position={data['position']}, neighbors={data['neighbors']}")

# Plot empty graph
plot_empty_graph(graph, title="Empty Graph Structure")

# Measure runtimes
def measure_time(func, graph, target_string, runs=10):
    times = []
    result = None
    for i in range(runs):
        stdout = sys.stdout
        sys.stdout = StringIO()
        start = time.time()
        result = func(graph, target_string)
        times.append(time.time() - start)
        sys.stdout = stdout
    mean_time = statistics.mean(times)
    std_time = statistics.stdev(times) if runs > 1 else 0
    return result, mean_time, std_time

# Run original and CUDA algorithms
algorithms = [
    ("Classic DFS", find_string_classic_dfs),
    ("BFS", find_string_bfs),
    ("Custom DFS No Memo", find_string_custom_dfs_no_memo),
    ("Custom DFS With Memo", find_string_custom_dfs_with_memo),
    ("Custom DFS Early Pruning", find_string_custom_dfs_with_early_pruning),
    ("Custom DFS A* Search", find_string_custom_dfs_with_heuristic_driven_search_astar),
    ("CUDA Classic DFS", find_string_classic_dfs_cuda),
    ("CUDA BFS", find_string_bfs_cuda),
    ("CUDA Custom DFS No Memo", find_string_custom_dfs_no_memo_cuda),
    ("CUDA Custom DFS With Memo", find_string_custom_dfs_with_memo_cuda),
    ("CUDA Custom DFS Early Pruning", find_string_custom_dfs_with_early_pruning_cuda),
    ("CUDA Custom DFS A* Search", find_string_custom_dfs_with_heuristic_driven_search_astar_cuda)
]

results = {}
for name, func in algorithms:
    result, mean_time, std_time = measure_time(func, graph, target_string)
    results[name] = {"result": result, "mean_time": mean_time, "std_time": std_time}
    if result['found']:
        print(f"\n✅ {name}: String found.")
        plot_traversal(graph, target_string, result['path'], result['log'], name)
    else:
        print(f"\n❌ {name}: String not found.")
        plot_traversal(graph, target_string, result['path'], result['log'], name)
        print(f"No complete path found, returning max steps: {result['sequential_steps']}")

# Original summary table
print("\n🔍 Original Comparison Metrics:")
print(f"{'Metric':<30} {'Classic DFS':<20} {'BFS':<20} {'Custom DFS No Memo':<20} {'Custom DFS With Memo':<20} {'Custom DFS Early Pruning':<20} {'Custom DFS A* Search':<20}")
print(f"{'-'*150}")
print(f"{'Found String?':<30} {str(results['Classic DFS']['result']['found']):<20} {str(results['BFS']['result']['found']):<20} {str(results['Custom DFS No Memo']['result']['found']):<20} {str(results['Custom DFS With Memo']['result']['found']):<20} {str(results['Custom DFS Early Pruning']['result']['found']):<20} {str(results['Custom DFS A* Search']['result']['found']):<20}")
print(f"{'Runtime (seconds)':<30} {results['Classic DFS']['mean_time']:.6f} ± {results['Classic DFS']['std_time']:.6f}    {results['BFS']['mean_time']:.6f} ± {results['BFS']['std_time']:.6f}    {results['Custom DFS No Memo']['mean_time']:.6f} ± {results['Custom DFS No Memo']['std_time']:.6f}    {results['Custom DFS With Memo']['mean_time']:.6f} ± {results['Custom DFS With Memo']['std_time']:.6f}    {results['Custom DFS Early Pruning']['mean_time']:.6f} ± {results['Custom DFS Early Pruning']['std_time']:.6f}    {results['Custom DFS A* Search']['mean_time']:.6f} ± {results['Custom DFS A* Search']['std_time']:.6f}")
print(f"{'Sequential Steps':<30} {results['Classic DFS']['result']['sequential_steps']:<20} {results['BFS']['result']['sequential_steps']:<20} {results['Custom DFS No Memo']['result']['sequential_steps']:<20} {results['Custom DFS With Memo']['result']['sequential_steps']:<20} {results['Custom DFS Early Pruning']['result']['sequential_steps']:<20} {results['Custom DFS A* Search']['result']['sequential_steps']:<20}")
print(f"{'Jumps (non-neighbor hops)':<30} {results['Classic DFS']['result']['jumps']:<20} {results['BFS']['result']['jumps']:<20} {results['Custom DFS No Memo']['result']['jumps']:<20} {results['Custom DFS With Memo']['result']['jumps']:<20} {results['Custom DFS Early Pruning']['result']['jumps']:<20} {results['Custom DFS A* Search']['result']['jumps']:<20}")

# CUDA summary table
print("\n🔍 CUDA Parallelized Comparison Metrics:")
print(f"{'Metric':<30} {'CUDA Classic DFS':<20} {'CUDA BFS':<20} {'CUDA Custom DFS No Memo':<20} {'CUDA Custom DFS With Memo':<20} {'CUDA Custom DFS Early Pruning':<20} {'CUDA Custom DFS A* Search':<20}")
print(f"{'-'*150}")
print(f"{'Found String?':<30} {str(results['CUDA Classic DFS']['result']['found']):<20} {str(results['CUDA BFS']['result']['found']):<20} {str(results['CUDA Custom DFS No Memo']['result']['found']):<20} {str(results['CUDA Custom DFS With Memo']['result']['found']):<20} {str(results['CUDA Custom DFS Early Pruning']['result']['found']):<20} {str(results['CUDA Custom DFS A* Search']['result']['found']):<20}")
print(f"{'Runtime (seconds)':<30} {results['CUDA Classic DFS']['mean_time']:.6f} ± {results['CUDA Classic DFS']['std_time']:.6f}    {results['CUDA BFS']['mean_time']:.6f} ± {results['CUDA BFS']['std_time']:.6f}    {results['CUDA Custom DFS No Memo']['mean_time']:.6f} ± {results['CUDA Custom DFS No Memo']['std_time']:.6f}    {results['CUDA Custom DFS With Memo']['mean_time']:.6f} ± {results['CUDA Custom DFS With Memo']['std_time']:.6f}    {results['CUDA Custom DFS Early Pruning']['mean_time']:.6f} ± {results['CUDA Custom DFS Early Pruning']['std_time']:.6f}    {results['CUDA Custom DFS A* Search']['mean_time']:.6f} ± {results['CUDA Custom DFS A* Search']['std_time']:.6f}")
print(f"{'Sequential Steps':<30} {results['CUDA Classic DFS']['result']['sequential_steps']:<20} {results['CUDA BFS']['result']['sequential_steps']:<20} {results['CUDA Custom DFS No Memo']['result']['sequential_steps']:<20} {results['CUDA Custom DFS With Memo']['result']['sequential_steps']:<20} {results['CUDA Custom DFS Early Pruning']['result']['sequential_steps']:<20} {results['CUDA Custom DFS A* Search']['result']['sequential_steps']:<20}")
print(f"{'Jumps (non-neighbor hops)':<30} {results['CUDA Classic DFS']['result']['jumps']:<20} {results['CUDA BFS']['result']['jumps']:<20} {results['CUDA Custom DFS No Memo']['result']['jumps']:<20} {results['CUDA Custom DFS With Memo']['result']['jumps']:<20} {results['CUDA Custom DFS Early Pruning']['result']['jumps']:<20} {results['CUDA Custom DFS A* Search']['result']['jumps']:<20}")

# LaTeX table for CUDA runtimes
latex_table = r"""
\documentclass{article}
\usepackage{xcolor}
\begin{document}
\begin{table}[h]
\centering
\caption{CUDA Parallelized Algorithm Runtimes}
\begin{tabular}{|l|c|c|c|c|c|c|}
\hline
\textbf{Metric} & \textbf{CUDA Classic DFS} & \textbf{CUDA BFS} & \textbf{CUDA Custom DFS No Memo} & \textbf{CUDA Custom DFS With Memo} & \textbf{CUDA Custom DFS Early Pruning} & \textbf{CUDA Custom DFS A* Search} \\
\hline
Found String? & %s & %s & %s & %s & %s & %s \\
\hline
Runtime (s) & %.6f $\pm$ %.6f & %.6f $\pm$ %.6f & %.6f $\pm$ %.6f & %.6f $\pm$ %.6f & %.6f $\pm$ %.6f & %.6f $\pm$ %.6f \\
\hline
Sequential Steps & %d & %d & %d & %d & %d & %d \\
\hline
Jumps & %d & %d & %d & %d & %d & %d \\
\hline
\end{tabular}
\end{table}
\end{document}
""" % (
    str(results['CUDA Classic DFS']['result']['found']),
    str(results['CUDA BFS']['result']['found']),
    str(results['CUDA Custom DFS No Memo']['result']['found']),
    str(results['CUDA Custom DFS With Memo']['result']['found']),
    str(results['CUDA Custom DFS Early Pruning']['result']['found']),
    str(results['CUDA Custom DFS A* Search']['result']['found']),
    results['CUDA Classic DFS']['mean_time'], results['CUDA Classic DFS']['std_time'],
    results['CUDA BFS']['mean_time'], results['CUDA BFS']['std_time'],
    results['CUDA Custom DFS No Memo']['mean_time'], results['CUDA Custom DFS No Memo']['std_time'],
    results['CUDA Custom DFS With Memo']['mean_time'], results['CUDA Custom DFS With Memo']['std_time'],
    results['CUDA Custom DFS Early Pruning']['mean_time'], results['CUDA Custom DFS Early Pruning']['std_time'],
    results['CUDA Custom DFS A* Search']['mean_time'], results['CUDA Custom DFS A* Search']['std_time'],
    results['CUDA Classic DFS']['result']['sequential_steps'],
    results['CUDA BFS']['result']['sequential_steps'],
    results['CUDA Custom DFS No Memo']['result']['sequential_steps'],
    results['CUDA Custom DFS With Memo']['result']['sequential_steps'],
    results['CUDA Custom DFS Early Pruning']['result']['sequential_steps'],
    results['CUDA Custom DFS A* Search']['result']['sequential_steps'],
    results['CUDA Classic DFS']['result']['jumps'],
    results['CUDA BFS']['result']['jumps'],
    results['CUDA Custom DFS No Memo']['result']['jumps'],
    results['CUDA Custom DFS With Memo']['result']['jumps'],
    results['CUDA Custom DFS Early Pruning']['result']['jumps'],
    results['CUDA Custom DFS A* Search']['result']['jumps']
)

# Save LaTeX table
with open('cuda_runtimes.tex', 'w') as f:
    f.write(latex_table)
print("\n✅ LaTeX table saved as 'cuda_runtimes.tex'")