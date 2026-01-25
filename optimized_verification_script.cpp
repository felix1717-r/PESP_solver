#include <set>
#include <vector>
#include <list>
#include <map>
#include <iostream>
#include <fstream>
#include <cassert>
#include <cstdlib>
#include <queue>
#include <algorithm>
#include <filesystem>
#include <optional>
#include <future>
#include <mutex>
#include <thread>
#include <shared_mutex>

using namespace std;
namespace fs = std::filesystem;

// Structure to represent a neighbor in the graph
struct Neighbor {
    int n;     // Neighbor node
    int l;     // Lower bound of the edge
    int id;    // Edge ID
    int order; // Order of the edge (1 for forward, -1 for backward)

    Neighbor(int _n, int _l, int _id=0, int _order=1) : n(_n), l(_l), id(_id), order(_order) {}

    bool operator< (const Neighbor& other) const {
        return (n < other.n);
    }
};

// Structure to represent an edge in the graph
struct Edge {
    int from;   // Start node of the edge
    int to;     // End node of the edge
    int weight; // Weight of the edge
    int lower;  // Lower bound of the edge
    int upper;  // Upper bound of the edge
    int id;     // Edge ID

    Edge(int f, int t, int w, int l, int u, int i) : from(f), to(t), weight(w), lower(l), upper(u), id(i){}    

    bool operator< (const Edge& other) const {
        return (id < other.id);
    }
};

typedef set<Edge> Graph; // Define Graph as a set of edges

// Union-Find data structure to support Kruskal's algorithm
class UnionFind {
public:
    UnionFind(int n) : parent(n), rank(n, 0) {
        for (int i = 0; i < n; ++i) parent[i] = i;
    }

    // Find the root of the set containing x with path compression
    int find(int x) {
        if (parent[x] != x) {
            parent[x] = find(parent[x]);
        }
        return parent[x];
    }

    // Unite two sets containing x and y
    void unite(int x, int y) {
        int rootX = find(x);
        int rootY = find(y);
        if (rootX != rootY) {
            if (rank[rootX] > rank[rootY]) {
                parent[rootY] = rootX;
            } else if (rank[rootX] < rank[rootY]) {
                parent[rootX] = rootY;
            } else {
                parent[rootY] = rootX;
                rank[rootX]++;
            }
        }
    }

private:
    vector<int> parent; // Parent array
    vector<int> rank;   // Rank array to keep tree flat
};

// Class to implement Kruskal's algorithm for Minimum Spanning Tree (MST)
class Kruskal {
public:
    void solve(Graph g, int num_vertices);              // Solve the MST problem
    vector<list<Neighbor>> get_tree();                  // Get the tree structure of the MST
    Graph get_edgeset();                                // Get the edge set of the MST
private:
    Graph t; // Resulting MST edge set
};

// Class to represent the Event Activity Network (EAN)
class EAN {
public:
    void check();                                       // Check the feasibility of the timetable
    void read_activities(const string& file);           // Read activities from file
    void read_timetable(const string& file);            // Read timetable from file
    void write(const string& file);                     // Write results to file
private:
    Graph g; // The graph
    int num_vertices;
    int num_edges;
    map<int, int> lower_map;    // Map of lower bounds for each edge
    map<int, int> timetable;    // Map of timetable values for each edge

    shared_mutex smtx; // Shared mutex for thread safety
    mutex mtx;         // Mutex for infeasibility flag

    void bfs_cycle_detection(const Edge& outedge, const vector<list<Neighbor>>& tree, list<int>& cycle); // Detect cycles using BFS
};

// Implementation of Kruskal's algorithm
void Kruskal::solve(Graph g, int num_vertices) {
    UnionFind uf(num_vertices + 1); // +1 for 1-based indexing

    // Convert graph edges to vector and sort by weight
    vector<Edge> edges(g.begin(), g.end());
    sort(edges.begin(), edges.end(), [](const Edge& a, const Edge& b) { return a.weight < b.weight; });

    // Add edges to the MST while avoiding cycles
    for (const auto& edge : edges) {
        if (uf.find(edge.from) != uf.find(edge.to)) {
            t.insert(edge);
            uf.unite(edge.from, edge.to);
        }
    }
}

// Get the tree structure of the MST
vector<list<Neighbor>> Kruskal::get_tree() {
    int num_vertices = 0;
    for (const auto& edge : t) {
        num_vertices = max(num_vertices, max(edge.from, edge.to));
    }
    
    vector<list<Neighbor>> sol(num_vertices);
    for (const auto& edge : t) {
        sol[edge.from - 1].emplace_back(edge.to - 1, edge.lower, edge.id, 1);
        sol[edge.to - 1].emplace_back(edge.from - 1, edge.lower, edge.id, -1);
    }
    
    return sol;
}

// Get the edge set of the MST
Graph Kruskal::get_edgeset() {
    return t;
}

// Check the feasibility of the timetable
void EAN::check() {
    
    // Check if any edge's timetable value is outside its bounds
    for (const auto& edge : g) {
        if (edge.lower > timetable[edge.id] || edge.upper < timetable[edge.id]) {
            cout << "Infeasibility detected: Edge " << edge.id << "\n";
            exit(1);
        }
    }
    
    Kruskal kruskal;
    kruskal.solve(g, num_vertices);
    
    vector<list<Neighbor>> tree = kruskal.get_tree();
    Graph intree = kruskal.get_edgeset();
    Graph outtree;
    
    // Identify edges not in the MST
    for (const auto& edge : g) {
        if (intree.count(edge) == 0)
            outtree.insert(edge);
    }
    
    cout << "Calculating cycles...   ";
    cout << "\n";
    
    list<list<int>> cycles;
    vector<future<void>> futures;
    
    // Perform BFS cycle detection for each edge not in the MST
    for (const auto& outedge : outtree) {
        cycles.emplace_back();
        futures.push_back(async(launch::async, &EAN::bfs_cycle_detection, this, cref(outedge), cref(tree), ref(cycles.back())));
    }

    // Wait for all BFS tasks to complete
    for (auto& f : futures) {
        f.get();
    }
    
    cout << "\n";
    
    // Output feasibility result
    cout << "Timetable is feasible.\n";
    int objective = 0;
    for (const auto& edge : g) {
        objective += (timetable[edge.id] - lower_map[edge.id]) * edge.weight;
    }
    cout << "Objective is " << objective << "\n";
   
}

// Detect cycles using BFS and check for infeasibility
void EAN::bfs_cycle_detection(const Edge& outedge, const vector<list<Neighbor>>& tree, list<int>& cycle) {
    cycle.push_back(-outedge.id); // Start with the negation of the edge ID
    
    queue<int> q;
    set<int> marks;
    map<int, list<int>> path;
    
    q.push(outedge.from);
    marks.insert(outedge.from);
    list<int> emptylist;
    path[outedge.from] = emptylist;
    
    bool stilltogo = true;
    while (!q.empty() && stilltogo) {
        int v = q.front();
        q.pop();
        if (v == outedge.to)
            stilltogo = false;
        else {
            shared_lock<shared_mutex> lock(smtx); // Shared lock for reading tree
            for (auto& neighbor : tree[v - 1]) {
                int w = neighbor.n + 1;
                if (marks.count(w) == 0) {
                    marks.insert(w);
                    q.push(w);
                    path[w] = path[v];
                    if (neighbor.order == 1)
                        path[w].push_back(neighbor.id);
                    else
                        path[w].push_back(-neighbor.id);
                }
            }
        }
    }
    
    cycle.insert(cycle.end(), path[outedge.to].begin(), path[outedge.to].end());
    
    int cycletension = 0;
    for (int id : cycle) {
        if (id > 0)
            cycletension += timetable[id];
        else
            cycletension -= timetable[-id];
    }
    cycletension %= 60;
    
    // If cycle tension is non-zero, infeasibility is detected
    if (cycletension != 0) {
        lock_guard<mutex> lock(mtx);
        cout << "Infeasibility detected in cycle ";
        for (int id : cycle)
            cout << id << " ";
        cout << "\n";
        exit(1); // Exit the program if infeasibility is detected
    }
}

// Read activities from a file and construct the graph
void EAN::read_activities(const string& file) {
    num_vertices = 0;
    num_edges = 0;
    
    ifstream activities(file);
    if (!activities) {
        cerr << "Error opening activities file." << endl;
        throw runtime_error("Failed to open activities file.");
    }
    string line;
    while (getline(activities, line)) {
        if (line.empty() || !isdigit(line[0]))
            continue;

        int id, tail, head, min, max, weight;
    
        id = stoi(line);
        size_t pos = line.find(";");
        line = line.substr(pos + 1);
      
        tail = stoi(line);
        pos = line.find(";");
        line = line.substr(pos + 1);

        head = stoi(line);
        pos = line.find(";");
        line = line.substr(pos + 1);

        min = stoi(line);
        pos = line.find(";");
        line = line.substr(pos + 1);
    
        max = stoi(line);
        pos = line.find(";");
        line = line.substr(pos + 1);    

        weight = stoi(line);
        
        g.insert(Edge(tail, head, weight, min, max, id));
        num_vertices = std::max({tail, head, num_vertices});
        num_edges = std::max(num_edges, id);
        lower_map[id] = min;
    }
    
    activities.close();
}

// Read timetable values from a file
void EAN::read_timetable(const string& file) {
    ifstream timfile(file);
    if (!timfile) {
        cerr << "Error opening timetable file." << endl;
        throw runtime_error("Failed to open timetable file.");
    }
    string line;
    while (getline(timfile, line)) {
        if (line.empty() || !isdigit(line[0]))
            continue;

        int id, duration;
    
        id = stoi(line);
        size_t pos = line.find(";");
        line = line.substr(pos + 1);
      
        duration = stoi(line);
        pos = line.find(";");
        line = line.substr(pos + 1);

        timetable[id] = duration;
    }
    
    timfile.close();    
}

int main(int argc, char* argv[]) {
    if (argc != 3) {
        cout << "Usage: ./verification INSTANCEFILE SOLUTIONFILE\n";
        return 0;
    }
    
    try {
        EAN ean;
        ean.read_activities(argv[1]);
        ean.read_timetable(argv[2]);
        ean.check();
    } catch (const exception& e) {
        cerr << e.what() << endl;
        return 1;
    }
    
    return 0;
}

