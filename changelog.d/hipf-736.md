### Tests: Qwen4 native MTP batch occupancy

- The engine-loop harness checks the reported peak lane count on both loops (HIPF-736). It uses the order of commit events to prove overlap before it checks each terminal.
