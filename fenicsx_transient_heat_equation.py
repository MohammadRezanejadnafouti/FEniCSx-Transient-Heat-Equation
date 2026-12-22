# -------------------------------------------------------------------- #
# Mohammad Rezanejadnafouti (mxr861@case.edu)                          #
# Dept. of Civil Engineering                                           #
# Case Western Reserve University                                      #
# -------------------------------------------------------------------- #

# -------------------------------------------------------------------- #
# 2D transient heat equation using FEniCSx                             #
# Backward Euler time integration and manufactured solution            #
# Error evaluation, PyVista comparison and XDMF output                 #
# Adapted from Jorgen S. Dokken's FEniCSx tutorial                     #
# -------------------------------------------------------------------- #
# Source: https://jsdokken.com/dolfinx-tutorial/stable/chapter2/heat_code.html
# Tutorial license: CC BY 4.0
# https://creativecommons.org/licenses/by/4.0/
# Adaptations include mesh/time configuration and visualization.

import numpy as np
import matplotlib.pyplot as plt
from mpi4py import MPI
from dolfinx import mesh, fem, io
import ufl
from petsc4py import PETSc
from dolfinx.fem.petsc import assemble_matrix, assemble_vector, apply_lifting, set_bc
from dolfinx.fem import form

# Time parameters
T = 2.0
num_steps = 10
dt = T / num_steps
alpha = 3.0
beta = 1.2

# Mesh and space
nx=ny=8
domain = mesh.create_unit_square(MPI.COMM_WORLD,nx,ny)
V = fem.functionspace(domain , ("Lagrange" , 1))

# Boundary condition
u_D = fem.Function(V)
def exact_solution(x,t):
    return 1 + x[0]**2 + alpha*x[1]**2 + beta*t
t = 0.0
u_D.interpolate(lambda x: exact_solution(x,t))

tdim = domain.topology.dim
fdim = tdim -1 
domain.topology.create_connectivity(fdim,tdim)
boundary_facet = mesh.exterior_facet_indices(domain.topology)
boundary_dofs = fem.locate_dofs_topological(V,fdim,boundary_facet)
bc = fem.dirichletbc(u_D,boundary_dofs)

# Initial condition
u_n = fem.Function(V)
u_n.interpolate(lambda x: exact_solution(x,t))

# Weak form
u = ufl.TrialFunction(V)
w = ufl.TestFunction(V)
f = fem.Constant(domain,PETSc.ScalarType(beta - 2 - 2*alpha))
a = w*u*ufl.dx + dt*ufl.dot(ufl.grad(w),ufl.grad(u))*ufl.dx
L = w*u_n*ufl.dx + dt*w*f*ufl.dx

a_form = form(a)
L_form = form(L)

A = assemble_matrix(a_form, bcs=[bc])
A.assemble()

solver = PETSc.KSP().create(domain.comm)
solver.setOperators(A)
solver.setType('preonly')
solver.getPC().setType('lu')
solver.getPC().setFactorSolverType('mumps')
u_sol = fem.Function(V)

# Time loop
for n in range(num_steps):
    t += dt
    u_D.interpolate(lambda x : exact_solution(x,t))
    b = assemble_vector(L_form)
    apply_lifting(b, [a_form], bcs=[[bc]])
    b.ghostUpdate(addv=PETSc.InsertMode.ADD,mode=PETSc.ScatterMode.REVERSE)
    set_bc(b,[bc])
    solver.solve(b , u_sol.x.petsc_vec)
    u_sol.x.scatter_forward()
    
    # Errors
    u_exact = fem.Function(V)
    u_exact.interpolate(lambda x : exact_solution(x,t))
    
    # L_2
    error_L2 = fem.assemble_scalar(form((u_exact-u_sol)**2*ufl.dx))
    error_L2 = np.sqrt(domain.comm.allreduce(error_L2, op=MPI.SUM))
    # L_inf
    local_max = np.max(np.abs(u_exact.x.array-u_sol.x.array))
    error_Linf = MPI.COMM_WORLD.allreduce(local_max, op=MPI.MAX)
    if MPI.COMM_WORLD.rank == 0:
        print(f't = {t:.2f} - L2 = {error_L2:.3e} - L_inf = {error_Linf:.3e}')
    u_n.x.array[:]= u_sol.x.array
    
# Plot exact vs numerical

#-------------------------------#
# 1D DOF-based comparison
if MPI.COMM_WORLD.rank == 0:
    coords = V.tabulate_dof_coordinates()
    u_num = u_sol.x.array
    u_exact_array = u_exact.x.array
    idx = np.argsort(coords[:,0] + coords[:,1])
    
    plt.figure()
    plt.plot(u_num[idx], label="Numerical")
    plt.plot(u_exact_array[idx], "--", label="Exact")
    plt.legend()
    plt.title("Numerical vs Exact Solution")
    plt.show()


#-------------------------------#
# Split View
import pyvista
pyvista.OFF_SCREEN = True
import dolfinx.plot

if MPI.COMM_WORLD.rank == 0:

    topology, cell_types, geometry = dolfinx.plot.vtk_mesh(V)
    grid = pyvista.UnstructuredGrid(topology, cell_types, geometry)

    plotter = pyvista.Plotter(shape=(1,2))

    # Numerical
    plotter.subplot(0,0)
    grid.point_data["Numerical"] = u_sol.x.array
    plotter.add_mesh(grid, scalars="Numerical", show_edges=True)
    plotter.add_text("Numerical")

    # Exact
    plotter.subplot(0,1)
    grid.point_data["Exact"] = u_exact.x.array
    plotter.add_mesh(grid, scalars="Exact", show_edges=True)
    plotter.add_text("Exact")

   

    if not pyvista.OFF_SCREEN:
        plotter.show()
    else:
        figure_mesh = plotter.screenshot('Compression_SplitView.png')
#-------------------------------#
# transparency
import pyvista
pyvista.OFF_SCREEN = True
import dolfinx.plot

if MPI.COMM_WORLD.rank == 0:
    plotter = pyvista.Plotter()
    topology, cell_types, geometry = dolfinx.plot.vtk_mesh(V)
    grid = pyvista.UnstructuredGrid(topology, cell_types, geometry)

    grid.point_data["Numerical"] = u_sol.x.array
    plotter.add_mesh(grid, scalars="Numerical", opacity=0.6)

    grid.point_data["Exact"] = u_exact.x.array
    plotter.add_mesh(grid, scalars="Exact", style="wireframe")
    if not pyvista.OFF_SCREEN:
        plotter.show()
    else:
        figure_mesh = plotter.screenshot('Compression_transparency.png')

    
# Save for Paraview
with io.XDMFFile(domain.comm, "heat_solution.xdmf", "w") as xdmf:
    xdmf.write_mesh(domain)
    xdmf.write_function(u_sol)
