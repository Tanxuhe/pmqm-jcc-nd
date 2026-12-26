#include "jcc/graph_algs.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace jcc {
namespace {
constexpr double kResidualEpsilon = 1e-9;
}

MultiOriginDijkstra::MultiOriginDijkstra(const Instance& instance)
    : instance_(instance), distance_(static_cast<std::size_t>(instance.n_nodes)),
      heap_(static_cast<std::size_t>(instance.n_nodes)),
      position_(static_cast<std::size_t>(instance.n_nodes)),
      result_(instance.commodities.size()) {}

void MultiOriginDijkstra::sift_up(int index) {
    while (index > 0) {
        const int parent = (index - 1) / 2;
        if (distance_[static_cast<std::size_t>(heap_[static_cast<std::size_t>(parent)])] <=
            distance_[static_cast<std::size_t>(heap_[static_cast<std::size_t>(index)])]) break;
        std::swap(heap_[static_cast<std::size_t>(parent)],heap_[static_cast<std::size_t>(index)]);
        position_[static_cast<std::size_t>(heap_[static_cast<std::size_t>(parent)])]=parent;
        position_[static_cast<std::size_t>(heap_[static_cast<std::size_t>(index)])]=index;
        index=parent;
    }
}

void MultiOriginDijkstra::sift_down(int index) {
    for (;;) {
        const int left=2*index+1;const int right=left+1;int smallest=index;
        if (left<heap_size_ && distance_[static_cast<std::size_t>(heap_[static_cast<std::size_t>(left)])] <
                               distance_[static_cast<std::size_t>(heap_[static_cast<std::size_t>(smallest)])]) smallest=left;
        if (right<heap_size_ && distance_[static_cast<std::size_t>(heap_[static_cast<std::size_t>(right)])] <
                                distance_[static_cast<std::size_t>(heap_[static_cast<std::size_t>(smallest)])]) smallest=right;
        if (smallest==index)break;
        std::swap(heap_[static_cast<std::size_t>(index)],heap_[static_cast<std::size_t>(smallest)]);
        position_[static_cast<std::size_t>(heap_[static_cast<std::size_t>(index)])]=index;
        position_[static_cast<std::size_t>(heap_[static_cast<std::size_t>(smallest)])]=smallest;
        index=smallest;
    }
}

void MultiOriginDijkstra::push_or_decrease(int node) {
    int& position=position_[static_cast<std::size_t>(node)];
    if (position==-1) {
        position=heap_size_;heap_[static_cast<std::size_t>(heap_size_++)]=node;sift_up(position);
    } else if (position>=0) sift_up(position);
}

int MultiOriginDijkstra::pop_min() {
    const int result=heap_[0];position_[static_cast<std::size_t>(result)]=-2;
    --heap_size_;
    if (heap_size_>0) {
        heap_[0]=heap_[static_cast<std::size_t>(heap_size_)];
        position_[static_cast<std::size_t>(heap_[0])]=0;sift_down(0);
    }
    return result;
}

const std::vector<double>& MultiOriginDijkstra::run(const double* arc_weights,std::size_t count) {
    if (count!=instance_.arcs.size())throw std::invalid_argument("Dijkstra arc-weight length mismatch");
    for (std::size_t a=0;a<count;++a) {
        if (!std::isfinite(arc_weights[a])||arc_weights[a]<-1e-12)
            throw std::invalid_argument("Dijkstra requires finite nonnegative arc weights");
    }
    std::fill(result_.begin(),result_.end(),std::numeric_limits<double>::infinity());
    for (std::size_t source_slot=0;source_slot<instance_.unique_sources.size();++source_slot) {
        std::fill(distance_.begin(),distance_.end(),std::numeric_limits<double>::infinity());
        std::fill(position_.begin(),position_.end(),-1);heap_size_=0;
        const int source=instance_.unique_sources[source_slot];
        distance_[static_cast<std::size_t>(source)]=0.0;push_or_decrease(source);
        while (heap_size_>0) {
            const int node=pop_min();const double base=distance_[static_cast<std::size_t>(node)];
            const int begin=instance_.out_offsets[static_cast<std::size_t>(node)];
            const int end=instance_.out_offsets[static_cast<std::size_t>(node+1)];
            for (int p=begin;p<end;++p) {
                const int arc_id=instance_.out_arcs[static_cast<std::size_t>(p)];
                const Arc& arc=instance_.arcs[static_cast<std::size_t>(arc_id)];
                const int next=arc.to;const double candidate=base+arc_weights[static_cast<std::size_t>(arc_id)];
                if (candidate+1e-15<distance_[static_cast<std::size_t>(next)]) {
                    distance_[static_cast<std::size_t>(next)]=candidate;push_or_decrease(next);
                }
            }
        }
        for (std::size_t k=0;k<instance_.commodities.size();++k) {
            if (static_cast<std::size_t>(instance_.commodity_source_slot[k])==source_slot) {
                result_[k]=distance_[static_cast<std::size_t>(instance_.commodities[k].destination)];
            }
        }
    }
    return result_;
}

DinicMaxFlow::DinicMaxFlow(const Instance& instance)
    : instance_(instance),head_(static_cast<std::size_t>(instance.n_nodes)),
      to_(2U*instance.arcs.size()),next_(2U*instance.arcs.size()),
      original_arc_(2U*instance.arcs.size()),residual_(2U*instance.arcs.size()),
      level_(static_cast<std::size_t>(instance.n_nodes)),current_(static_cast<std::size_t>(instance.n_nodes)),
      queue_(static_cast<std::size_t>(instance.n_nodes)),reachable_(static_cast<std::size_t>(instance.n_nodes),0) {
    if(instance.arcs.size()>static_cast<std::size_t>(std::numeric_limits<int>::max()/2))
        throw std::length_error("Dinic graph has too many arcs for indexed residual storage");
    result_.reachable.resize(static_cast<std::size_t>(instance.n_nodes));
    result_.cut_arcs.reserve(instance.arcs.size());
}

void DinicMaxFlow::add_edge(int from,int to,double capacity,int arc_id) {
    if(from<0||from>=instance_.n_nodes||to<0||to>=instance_.n_nodes)
        throw std::out_of_range("Dinic edge endpoint is out of range");
    if(edge_count_<0||static_cast<std::size_t>(edge_count_)+1U>=to_.size())
        throw std::length_error("Dinic residual edge storage is exhausted");
    const int forward=edge_count_++;to_[static_cast<std::size_t>(forward)]=to;
    residual_[static_cast<std::size_t>(forward)]=capacity;original_arc_[static_cast<std::size_t>(forward)]=arc_id;
    next_[static_cast<std::size_t>(forward)]=head_[static_cast<std::size_t>(from)];head_[static_cast<std::size_t>(from)]=forward;
    const int reverse=edge_count_++;to_[static_cast<std::size_t>(reverse)]=from;
    residual_[static_cast<std::size_t>(reverse)]=0.0;original_arc_[static_cast<std::size_t>(reverse)]=-1;
    next_[static_cast<std::size_t>(reverse)]=head_[static_cast<std::size_t>(to)];head_[static_cast<std::size_t>(to)]=reverse;
}

bool DinicMaxFlow::build_levels() {
    std::fill(level_.begin(),level_.end(),-1);int qhead=0,qtail=0;
    level_[static_cast<std::size_t>(source_)]=0;queue_[static_cast<std::size_t>(qtail++)]=source_;
    while(qhead<qtail) {
        const int node=queue_[static_cast<std::size_t>(qhead++)];
        std::size_t edge_steps=0;
        for(int edge=head_[static_cast<std::size_t>(node)];edge!=-1;edge=next_[static_cast<std::size_t>(edge)]) {
            if(++edge_steps>static_cast<std::size_t>(edge_count_))
                throw std::runtime_error("Dinic adjacency cycle detected while building levels");
            const int next=to_[static_cast<std::size_t>(edge)];
            if(residual_[static_cast<std::size_t>(edge)]>kResidualEpsilon && level_[static_cast<std::size_t>(next)]<0) {
                if(qtail>=static_cast<int>(queue_.size()))throw std::runtime_error("Dinic BFS queue overflow");
                level_[static_cast<std::size_t>(next)]=level_[static_cast<std::size_t>(node)]+1;
                queue_[static_cast<std::size_t>(qtail++)]=next;
            }
        }
    }
    return level_[static_cast<std::size_t>(sink_)]>=0;
}

double DinicMaxFlow::send_flow(int node,double amount) {
    if(node==sink_)return amount;
    int& edge=current_[static_cast<std::size_t>(node)];
    std::size_t edge_steps=0;
    while(edge!=-1) {
        if(++edge_steps>static_cast<std::size_t>(edge_count_))
            throw std::runtime_error("Dinic adjacency cycle detected while augmenting");
        const int next=to_[static_cast<std::size_t>(edge)];
        if(residual_[static_cast<std::size_t>(edge)]>kResidualEpsilon &&
           level_[static_cast<std::size_t>(next)]==level_[static_cast<std::size_t>(node)]+1) {
            const double sent=send_flow(next,std::min(amount,residual_[static_cast<std::size_t>(edge)]));
            if(sent>kResidualEpsilon) {
                residual_[static_cast<std::size_t>(edge)]-=sent;
                residual_[static_cast<std::size_t>(edge^1)]+=sent;return sent;
            }
        }
        edge=next_[static_cast<std::size_t>(edge)];
    }
    return 0.0;
}

const MinCutResult& DinicMaxFlow::solve(int source,int sink,const double* arc_capacity,
                                         std::size_t count,double stop_at) {
    if(source<0||source>=instance_.n_nodes||sink<0||sink>=instance_.n_nodes||source==sink)
        throw std::invalid_argument("Dinic source/sink is invalid");
    if(count!=instance_.arcs.size())throw std::invalid_argument("Dinic arc-capacity length mismatch");
    std::fill(head_.begin(),head_.end(),-1);edge_count_=0;source_=source;sink_=sink;
    for(std::size_t a=0;a<count;++a) {
        if(!std::isfinite(arc_capacity[a])||arc_capacity[a]<-1e-6)throw std::invalid_argument("Dinic capacity must be nonnegative");
        add_edge(instance_.arcs[a].from,instance_.arcs[a].to,std::clamp(arc_capacity[a],0.0,1.0),static_cast<int>(a));
    }
    double flow=0.0;
    while(build_levels()) {
        current_=head_;
        std::size_t augmentations=0;
        const std::size_t max_augmentations=static_cast<std::size_t>(edge_count_)+1U;
        for(;;) {
            const double sent=send_flow(source,std::numeric_limits<double>::infinity());
            if(sent<=kResidualEpsilon)break;
            if(++augmentations>max_augmentations)
                throw std::runtime_error("Dinic blocking-flow augmentation guard exceeded");
            flow+=sent;
        }
        if(flow>=stop_at && stop_at>0.0) {
            // Continue to exact max flow; stop_at is a caller-side separation threshold only.
        }
    }
    std::fill(reachable_.begin(),reachable_.end(),0);int qhead=0,qtail=0;
    reachable_[static_cast<std::size_t>(source)]=1;queue_[static_cast<std::size_t>(qtail++)]=source;
    while(qhead<qtail) {
        const int node=queue_[static_cast<std::size_t>(qhead++)];
        std::size_t edge_steps=0;
        for(int e=head_[static_cast<std::size_t>(node)];e!=-1;e=next_[static_cast<std::size_t>(e)]) {
            if(++edge_steps>static_cast<std::size_t>(edge_count_))
                throw std::runtime_error("Dinic adjacency cycle detected while extracting min cut");
            const int next=to_[static_cast<std::size_t>(e)];
            if(residual_[static_cast<std::size_t>(e)]>kResidualEpsilon && reachable_[static_cast<std::size_t>(next)]==0) {
                if(qtail>=static_cast<int>(queue_.size()))throw std::runtime_error("Dinic min-cut queue overflow");
                reachable_[static_cast<std::size_t>(next)]=1;queue_[static_cast<std::size_t>(qtail++)]=next;
            }
        }
    }
    result_.max_flow=flow;result_.cut_arcs.clear();
    std::copy(reachable_.begin(),reachable_.end(),result_.reachable.begin());
    for(std::size_t a=0;a<count;++a) {
        const Arc& arc=instance_.arcs[a];
        if(reachable_[static_cast<std::size_t>(arc.from)]!=0 && reachable_[static_cast<std::size_t>(arc.to)]==0)
            result_.cut_arcs.push_back(static_cast<int>(a));
    }
    return result_;
}

}  // namespace jcc
