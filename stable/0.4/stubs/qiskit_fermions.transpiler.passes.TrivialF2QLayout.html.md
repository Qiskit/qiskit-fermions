# TrivialF2QLayout

### *class* TrivialF2QLayout

Trivially maps $n$ fermionic modes to $n$ qubits.

Bases: `GenericPass`[`DAGCircuit`, `DAGCircuit`]

This pass simply populates the `f2q_layout` field of the
`property_set`, with a dictionary associating each
[`FermionicRegister`](qiskit_fermions.circuit.FermionicRegister.html.md#qiskit_fermions.circuit.FermionicRegister) with an equally sized
`QuantumRegister`.

### Methods

#### run(dag)

Runs this analysis pass.

* **Parameters:**
  **dag** (*DAGCircuit*) – the DAG circuit representation of a [`FermionicCircuit`](qiskit_fermions.circuit.FermionicCircuit.html.md#qiskit_fermions.circuit.FermionicCircuit).
* **Returns:**
  The unchanged input. But the `property_set` of this transpilation pipeline will
  be updated.
* **Return type:**
  *DAGCircuit*

### Inherited Methods

#### execute(passmanager_ir, state, callback=None)

Execute optimization task for input Qiskit IR.

* **Parameters:**
  * **passmanager_ir** (*IR*) – Qiskit IR to optimize.
  * **state** (*PassManagerState*) – State associated with workflow execution by the pass manager itself.
  * **callback** ([*Callable*](https://docs.python.org/3/library/collections.abc.html#collections.abc.Callable) *[* *[**Task* *,* *IR_OUT* *,* *PropertySet* *,* [*float*](https://docs.python.org/3/builtins/functions.html#float) *,* [*int*](https://docs.python.org/3/builtins/functions.html#int) *]* *,* *None* *]*  *|* *None*) – A callback function which is called per execution of optimization task.
* **Returns:**
  Optimized Qiskit IR and state of the workflow.
* **Return type:**
  [tuple](https://docs.python.org/3/builtins/stdtypes.html#tuple)[*IR_OUT*, *PassManagerState*]

#### name()

Name of the pass.

* **Return type:**
  [str](https://docs.python.org/3/builtins/stdtypes.html#str)

#### update_status(state, run_state)

Update workflow status.

* **Parameters:**
  * **state** (*PassManagerState*) – Pass manager state to update.
  * **run_state** (*RunState*) – Completion status of current task.
* **Returns:**
  Updated pass manager state.
* **Return type:**
  *PassManagerState*
