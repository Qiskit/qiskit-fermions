# F2QSynthesisPlugin

### *class* F2QSynthesisPlugin(\*args, \*\*kwargs)

The protocol for plugins to the [`F2QSynthesis`](qiskit_fermions.transpiler.passes.F2QSynthesis.html.md#qiskit_fermions.transpiler.passes.F2QSynthesis) transpiler pass.

Bases: [`Protocol`](https://docs.python.org/3/library/typing.html#typing.Protocol)

### Methods

#### run(in_node, out_dag, , f2q_layout)

Translates the provided fermion-based circuit instruction to a qubit-based one.

* **Parameters:**
  * **in_node** (*DAGOpNode*) – a fermion-based circuit instruction stored in a
    `DAGOpNode`. Specifically, this guarantees that
    `op` is of type [`FermionicGate`](qiskit_fermions.circuit.FermionicGate.html.md#qiskit_fermions.circuit.FermionicGate).
  * **out_dag** (*DAGCircuit*) – the qubit-based `DAGCircuit` into which this plugin
    must insert the translated circuit instruction.
  * **f2q_layout** ([*dict*](https://docs.python.org/3/builtins/stdtypes.html#dict) *[**QuantumRegister* *,* *QuantumRegister* *]*) – the [`F2QLayout`](qiskit_fermions.transpiler.F2QLayout.html.md#qiskit_fermions.transpiler.F2QLayout) setting that is global to
    the transpilation process. It is the plugin’s responsibility to respect this mapping
    of [`FermionicRegister`](qiskit_fermions.circuit.FermionicRegister.html.md#qiskit_fermions.circuit.FermionicRegister) to
    `QuantumRegister`.
* **Return type:**
  None
