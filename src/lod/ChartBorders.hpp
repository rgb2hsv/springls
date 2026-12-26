#pragma once
// meshlet-optimizer's border coarsening (SimplifyRegionBorders) for the charts of a triangle mesh (faceRegion): the
// borders between charts break into chains from junction to junction (three or more charts, or the mesh's own
// border); while a chain's edges are shorter on average than targetScale times its two charts' inner edges, its
// shortest edge is collapsed, one end onto the other, which stays. Junctions, inner vertexes and open borders never
// move; a collapse that would fold a triangle (flip it, turn it more than maxNormalChangeDegrees, or flatten it),
// break the link condition, or change a chart's topology is refused. So the charts keep their corners and their
// neighbors, and the borders stay where they were, only coarser. Only src/lod/mopt/ChartBorders.cpp sees
// meshlet-optimizer itself.
#include <lod/TriangleSurface3D.hpp>

namespace springls
{
// Returns whether any border edge was collapsed. The collapsed triangles are dropped (with their faceRegion
// entries), and so are the vertexes no triangle uses: vertex indexes change.
bool SimplifyChartBorders(TriangleSurface &mesh, double targetScale = 1.0, double maxNormalChangeDegrees = 60.0);
}  // namespace springls
