// Narrow phase for the offline transfer search. Coordinates are in metres.
#include <BulletCollision/CollisionShapes/btConvexHullShape.h>
#include <BulletCollision/NarrowPhaseCollision/btGjkPairDetector.h>
#include <BulletCollision/NarrowPhaseCollision/btGjkEpaPenetrationDepthSolver.h>
#include <BulletCollision/NarrowPhaseCollision/btPointCollector.h>
#include <BulletCollision/NarrowPhaseCollision/btVoronoiSimplexSolver.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

struct Body {
    std::unique_ptr<btConvexHullShape> shape;
    btVector3 low;
    btVector3 high;
};
using Bodies = std::vector<Body>;

extern "C" Bodies* make_bodies(const double* vertices, const int* offsets, int count) {
    auto* bodies = new Bodies;
    for (int i = 0; i < count; ++i) {
        auto shape = std::make_unique<btConvexHullShape>();
        shape->setMargin(0);
        btVector3 low(1e6, 1e6, 1e6), high(-1e6, -1e6, -1e6);
        for (int v = offsets[i]; v < offsets[i+1]; ++v) {
            btVector3 point(vertices[3*v], vertices[3*v+1], vertices[3*v+2]);
            shape->addPoint(point, false);
            low.setMin(point);
            high.setMax(point);
        }
        shape->recalcLocalAabb();
        bodies->push_back({std::move(shape), low, high});
    }
    return bodies;
}

extern "C" void free_bodies(Bodies* bodies) { delete bodies; }

extern "C" void minimum_distance(const Bodies* bodies, const double* frames,
                                 const int* pairs, int count, double* result,
                                 int* closest) {
    std::vector<btTransform> transforms;
    std::vector<btVector3> lows, highs;
    for (size_t i = 0; i < bodies->size(); ++i) {
        const double* f = frames + 12*i;
        const btMatrix3x3 rotation(f[3], f[4], f[5], f[6], f[7], f[8], f[9], f[10], f[11]);
        const btTransform tf(rotation, btVector3(f[0], f[1], f[2]));
        transforms.push_back(tf);
        const auto& b = (*bodies)[i];
        const btVector3 center = tf * ((b.low + b.high) * .5);
        const btVector3 half = (b.high - b.low) * .5;
        const btMatrix3x3 absolute = rotation.absolute();
        const btVector3 extent(absolute[0].dot(half), absolute[1].dot(half), absolute[2].dot(half));
        lows.push_back(center-extent); highs.push_back(center+extent);
    }
    double margin = *result;
    int nearest = -1;
    btVoronoiSimplexSolver simplex;
    btGjkEpaPenetrationDepthSolver penetration;
    for (int k = 0; k < count; ++k) {
        const int i = pairs[3*k], j = pairs[3*k+1];
        const bool include_margin = pairs[3*k+2];
        btVector3 separation = lows[i] - highs[j];
        separation.setMax(lows[j] - highs[i]);
        separation.setMax(btVector3(0,0,0));
        const double limit = include_margin ? std::max(margin, 0.00005) : .00005;
        if (separation.length2() > limit*limit) continue;
        simplex.reset();
        btGjkPairDetector detector((*bodies)[i].shape.get(), (*bodies)[j].shape.get(),
                                   &simplex, &penetration);
        btGjkPairDetector::ClosestPointInput input;
        input.m_transformA = transforms[i];
        input.m_transformB = transforms[j];
        btPointCollector output;
        detector.getClosestPoints(input, output, nullptr);
        if (!output.m_hasResult) {
            // A GJK failure for overlapping AABBs must not pass the preflight.
            if (separation.length2() < 1e-12) {
                *result = -.001; *closest = k; return;
            }
            continue;
        }
        if (output.m_distance < -.00005) {
            *result = output.m_distance; *closest = k; return;
        }
        if (include_margin && output.m_distance < margin) {
            margin = output.m_distance; nearest = k;
        }
    }
    *result = margin; *closest = nearest;
}
