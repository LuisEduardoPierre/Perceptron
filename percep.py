import os

class Perceptron:
    def __init__(self, num_entradas, max_epocas=100):
        self.num_entradas = num_entradas
        self.max_epocas = max_epocas
    
        self.pesos = [0.0] * num_entradas 

    def _soma_ponderada(self, entrada):

        soma = 0.0  
        for i in range(self.num_entradas):
            soma += self.pesos[i] * entrada[i] 
        return soma

    def _funcao_transferencia(self, soma):

        return 1 if soma >= 0 else 0


    def treinar(self, dados_treinamento, saidas_esperadas, nomes_usuarios):
        print(f"Número de pesos (sem Bias): {len(self.pesos)}")
        print(f"Pesos iniciais antes do treino: {self.pesos}\n")
        
        for epoca in range(self.max_epocas):
            erros_totais = 0
            
            for i, (entrada, saida_esperada) in enumerate(zip(dados_treinamento, saidas_esperadas)):
                usuario = nomes_usuarios[i]

                soma = self._soma_ponderada(entrada)
                saida_calculada = self._funcao_transferencia(soma)
                erro = saida_esperada - saida_calculada

                if erro != 0:
                    erros_totais += 1
                    
                    print(f"Epoca {epoca+1}, {usuario}: Erro! Esperada: {saida_esperada}, Obtida: {saida_calculada}")

                    # --- Lógica do Perceptron de Rosenblatt (Add/Subtract) ---
                    
                    if saida_calculada == 0:
                        # 3b) Saída 0, Esperada 1 (Deveria ter disparado): ADICIONA a entrada.
                        print("    Regra: ADICIONAR sinais de entrada.")
                        for j in range(self.num_entradas):
                            self.pesos[j] += entrada[j] 
                            
                    elif saida_calculada == 1:
                        # 3c) Saída 1, Esperada 0 (Disparou demais): SUBTRAI a entrada.
                        print("    Regra: SUBTRAIR sinais de entrada.")
                        for j in range(self.num_entradas):
                            self.pesos[j] -= entrada[j] 
                            
                    # A limitação de peso foi removida aqui.
                    print(f"    Novos Pesos: {self.pesos}")
            
            if erros_totais == 0:
                print(f"\n--- CONVERGÊNCIA ALCANÇADA NA ÉPOCA {epoca + 1} ---")
                break
            
        print(f"\nTreinamento finalizado. Pesos finais: {self.pesos}")

    def prever(self, entrada):
        """ Faz uma previsão usando os pesos atuais. """
        soma = self._soma_ponderada(entrada)
        return self._funcao_transferencia(soma)

    # Métodos salvar_pesos e carregar_pesos (inalterados, apenas para persistência)
    def salvar_pesos(self, nome_arquivo="pesos_perceptron.txt"):
        """ Salva os pesos treinados em um arquivo de texto, usando UTF-8. """
        try:
            with open(nome_arquivo, 'w', encoding='utf-8') as f:
                for peso in self.pesos:
                    f.write(f"{peso}\n")
            print(f"\n[OK] Pesos salvos com sucesso em: {nome_arquivo}")
        except Exception as e:
            print(f"\n[ERRO] Falha ao salvar os pesos: {e}")

    def carregar_pesos(self, nome_arquivo="pesos_perceptron.txt"):
        """ Carrega os pesos de um arquivo de texto. """
        if not os.path.exists(nome_arquivo):
             print(f"[INFO] Arquivo de pesos '{nome_arquivo}' nao encontrado. Iniciando com pesos zerados.")
             return False
        try:
            with open(nome_arquivo, 'r', encoding='utf-8') as f:
                pesos_carregados = [float(line.strip()) for line in f]
            if len(pesos_carregados) == self.num_entradas:
                self.pesos = pesos_carregados
                print(f"[OK] Pesos carregados com sucesso de: {nome_arquivo}")
                return True
            else:
                print(f"[ERRO] Arquivo {nome_arquivo} possui numero de pesos incompativel.")
                return False
        except Exception as e:
            print(f"[ERRO] Falha ao carregar/converter os pesos: {e}. Iniciando com pesos zerados.")
            return False


# --- BLOCO DE EXECUÇÃO E TESTE (Contexto Divimais) ---

USUARIOS = ['Maicon', 'Rochelle', 'Dru']
# [Deve, Empréstimo Ativo, Nome Sujo]
ANALISE = [[1, 0, 1], [0, 1, 0], [0, 0, 0]]
SAIDAS_ESPERADAS = [0, 0, 1] # Maicon (0 - Reprovado), Rochelle (0 - Reprovado), Dru (1 - Aprovado)

NUM_CARACTERISTICAS = 3
MAX_EPOCAS = 100
NOME_DO_ARQUIVO_PESOS = "pesos_divimais_sem_restricao.txt"

print("##################################################")
print("### INICIANDO O PERCEPTRON (CRÉDITO DIVIMAIS) ###")
print("##################################################")

perceptron = Perceptron(num_entradas=NUM_CARACTERISTICAS, max_epocas=MAX_EPOCAS) 
pesos_carregados = perceptron.carregar_pesos(NOME_DO_ARQUIVO_PESOS)

if not pesos_carregados:
    print("\n--- TREINAMENTO INICIADO ---")
    perceptron.treinar(ANALISE, SAIDAS_ESPERADAS, USUARIOS)
    perceptron.salvar_pesos(NOME_DO_ARQUIVO_PESOS)
else:
    print("\n--- TREINAMENTO IGNORADO (Pesos carregados) ---")


# --- TESTE FINAL ---
print("\n##################################################")
print("### TESTE DE PREVISÕES FINAIS ###")
print("##################################################")

for usuario, entrada, esperada in zip(USUARIOS, ANALISE, SAIDAS_ESPERADAS):
    previsao = perceptron.prever(entrada)
    print(f"Usuário: {usuario} (Entrada: {entrada}) -> Esperado: {esperada}, Previsão: {previsao}")
