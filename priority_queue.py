import heapq


class PriorityQueue:

    def __init__(self):
        self.heap = []

    def inserir(self, nome, idade, risco):
        heapq.heappush(
            self.heap,
            (
                -risco,
                {
                    "nome": nome,
                    "idade": idade,
                    "risco": risco
                }
            )
        )

    def chamar_proximo(self):

        if not self.heap:
            return None

        return heapq.heappop(self.heap)[1]

    def listar(self):

        pacientes = sorted(self.heap)

        resultado = []

        for posicao, (_, paciente) in enumerate(
            pacientes,
            start=1
        ):

            resultado.append({

                "posicao": posicao,

                "nome": paciente["nome"],

                "idade": paciente["idade"],

                "risco": paciente["risco"]

            })

        return resultado