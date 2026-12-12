"""
Created on Fri OKT 22 16:52:25 2022

@author: panagiotis filippakis
"""
# Importing the required modules
import numpy as np
import pandas as pd
import os
import threading
#from imblearn.under_sampling import CondensedNearestNeighbour
from time import time
# from matplotlib import pyplot
# from collections import Counter
# from numpy import where
#import csv
start = time()  # metraei o xronos
#parametroi
number_of_attr = int(input("Enter number of Attributes:"))
number_of_classes = int(input("Enter number of Classes:"))
number_of_colums = int(input("Enter number of Columns:"))

#Euclidean Distance
def eucledian(p1,p2):
    pa1=np.array(p1)
    pb1=np.asarray(pa1,dtype = float)
    #print('pb1',pb1)
    pa2=np.array(p2)
    pb2=np.asarray(pa2,dtype = float)
    #print('pb2',pb2)
    dist = np.linalg.norm(pb2-pb1)
    return np.argmin(dist)

# New Cnn##############################################################
def predict(data_ar):

    flag1 = True  # metabliti termatismou while
    flag2 = False  # mpike sto 1o if
    flag3 = False  # mkike sto elif
    flag4 = False  # mkike sto else
    print('flag1', flag1)
    train_set = pd.DataFrame(data_ar)
    print('train_set\n', train_set)
    cs_set = pd.DataFrame()  # condensing set
    temp = pd.DataFrame()  # temporary set


    while flag1:
        for i in range(0, train_set.shape[0]):
            if (cs_set.shape[0] == 0):
                cs_set = cs_set.append(train_set.iloc[i])  # proto stoixeio sto condesing set
                #cs_set=pd.concat(train_set.iloc[i])
                flag2 = True
                print ('cs_set',cs_set)


            elif (cs_set.shape[0] == 1):

                # A=cs_set.iloc[[0],[number_of_classes,number_of_colums-1]]
                # B=train_set.iloc[[i],[number_of_classes,number_of_colums-1]]
                #A_cs = np.array(cs_set.iloc[0, number_of_attr:number_of_colums])  # .reshape(1,number_of_classes)
                A_cs = np.array(cs_set.iloc[0,-1])
                print("A", A_cs)

                #B_tr = np.array(train_set.iloc[i, number_of_attr:number_of_colums])  # .reshape(1,number_of_classes)
                B_tr = np.array(train_set.iloc[i,-1])
                print("B", B_tr)
                hl = np.sum(np.not_equal(A_cs, B_tr)) / float(A_cs.size)
                print("A size", float(A_cs.size))
                print('hl:', hl)

                if (hl==1.0):  # anoomoiotita claseeon**********
                    cs_set = cs_set.append(train_set.iloc[i])
                    flag3 = True

                else:

                    # temp=temp.append(train_set.iloc[i],ignore_index=True)
                    temp = temp.append(train_set.iloc[i])
                    print('temp:', temp)


            else:
                # print(i)
                # A1=train_set.iloc[[i],[0,number_of_attr-1]]
                #point_dist = []  # lista apothikeuei tis apostaseis ton stoixeion
                A1 = train_set.iloc[i, 0:number_of_attr]
                print('Á1:', A1)
                B1 = cs_set.iloc[:, 0:number_of_attr]
                m_index = eucledian(B1, A1)
                # for j in range(0, cs_set.shape[0]):
                #     B1_cs = cs_set.iloc[j, 0:number_of_attr]
                #     print(B1_cs)
                #     distances = eucledian(B1_cs, A1_tr)
                #     point_dist.append(distances)  # krata tis apostaseis ton elements
                #     print('distances:', point_dist)
                # m = min(point_dist)  # briskei tin mikroteri  apostasi tou point_dist
                #m_index = point_dist.index(m)  # briskei ton endikti tis mikroteris apostasis sto arxeio cs_set
                print('index_of_minimum distance:', m_index)
                A2_cs = cs_set.iloc[m_index, number_of_attr:number_of_colums]
                print(A2_cs)
                B2_tr = train_set.iloc[i, number_of_attr:number_of_colums]
                print(B2_tr)
                hl1 = np.sum(np.not_equal(A2_cs.to_numpy(), B2_tr.to_numpy())) / float(A2_cs.size)
                print('hl1:', hl1)

                # kritirio hl
                if (hl1==1.0):  # parametros Hamming Loss**********
                    cs_set = cs_set.append(train_set.iloc[i])
                    flag4 = True


                else:

                    # temp=temp.append(train_set.iloc[i],ignore_index=True)
                    temp = temp.append(train_set.iloc[i])
                    # print('temp:',temp)

        if (flag2 is True or flag3 is True or flag4 is True):
            flag1 = True
            flag2 = False
            flag3 = False
            flag4 = False
            train_set = temp
        else:
            flag1 = False
    print ('cs_set',cs_set)
    print ('type_of_cs_set_in _function',type(cs_set))
    length_cs_set = cs_set.shape[0]

    return [cs_set, length_cs_set]




#list the full path of start files
def list_full_paths(directory):
    return [os.path.join(directory, file) for file in os.listdir(directory)]

#kiria sinartisi leitourgias
def gcnn (number_of_attr,number_of_classes,number_of_colums, name_of_dataset,to_store):
    lst = list(range(0, number_of_attr))

    # Main function
    data_ar_1=pd.read_csv(name_of_dataset,header=None)# *************get data from start
    train_set = pd.DataFrame(data_ar_1)  # make list to dataframe
    print('train_set_start\n', train_set)
    lenth_train_set=train_set.shape[0]#megethos to arxikou train
    print('megethos train set',lenth_train_set)
    for i in range(number_of_attr, number_of_colums):
        #j = j + 1
        j = i - number_of_attr + 1 #gia arithmisi ton arxeion cnn kai merged arxeia
        # train_data=train_set.iloc[:, [0,1, i]]#grab for train attributes with 1st class
        X = train_set.iloc[:, 0:number_of_attr]  # grab only attributes
        y = train_set.iloc[:, i]  # grab only classes
        train_data = pd.concat([X, y], axis=1)  # merge columns in train
        print('train_data with current class\n', train_data)

        #++++++++++++++++++++++++++++++++++++++++++call Cnn Algorithm
        cs_set=predict(train_data)
        cs_set_df=cs_set[0]#return from function

        print('Cnn_data_' + str(j) + '\n', cs_set_df)

        total_df = pd.merge(train_set, cs_set_df, right_on=lst, left_on=lst, how='inner')
        # drop assists columns
        total_df = total_df.iloc[:, :-1]
        print('Merged dataframe, train and Cnn Data\n', total_df)

        total_df.to_csv(to_store + "/Merged_" + str(j) + ".csv", header=False, index=False,encoding='utf-8')

    # **************************MERGE CNN FILES IN ONE BIG CNN FILE
    cnt=number_of_attr
    df = pd.DataFrame()#empty dataframe final
    frames=list()#lista me dataframes

    for k in range (1, number_of_classes+1):
        temp = pd.read_csv(to_store + '/Merged_' + str(k) + '.csv', header=None)  # *************get data from Merged files 1,2,3,4..
        takis_1 = temp.loc[temp[cnt] == 1]
        #print("takis_1\n",takis_1)

        frames.append(takis_1)
        cnt = cnt + 1


    result=pd.concat(frames)
    takis = result.drop_duplicates(keep='first')
    print ("Print takis_final\n",takis)
    takis.to_csv(to_store + "/GCNN_final.csv", header=False, index=False, encoding='utf-8')
    lenth_takis_final=takis.shape[0]
    print('final dataset lenth',lenth_takis_final)
    reduction_rate = (1 - (lenth_takis_final / lenth_train_set)) * 100
    print('reduction_rate',reduction_rate)



########################################################################################################################

#lista apo pou diabazei
full_path_list = list_full_paths(r'C:\Users\pit\PycharmProjects\GFCNN\train_sets')

data_ar_1 = pd.read_csv(full_path_list[0], header=None)  # *************get data from start
#print(data_ar_1)

store_directory=["C:/Users/pit/PycharmProjects/GFCNN/emotions/FINAL0", "C:/Users/pit/PycharmProjects/GFCNN/emotions/FINAL1", "C:/Users/pit/PycharmProjects/GFCNN/emotions/FINAL2", "C:/Users/pit/PycharmProjects/GFCNN/emotions/FINAL3", "C:/Users/pit/PycharmProjects/GFCNN/emotions/FINAL4"]
threads = []#lista me threads
#
threads.append(threading.Thread(target=gcnn, args=(number_of_attr , number_of_classes , number_of_colums, full_path_list[0] , store_directory[0])))
threads.append(threading.Thread(target=gcnn, args=(number_of_attr , number_of_classes , number_of_colums, full_path_list[1] , store_directory[1])))
threads.append(threading.Thread(target=gcnn, args=(number_of_attr , number_of_classes , number_of_colums, full_path_list[2] , store_directory[2])))
threads.append(threading.Thread(target=gcnn, args=(number_of_attr , number_of_classes , number_of_colums, full_path_list[3] , store_directory[3])))
threads.append(threading.Thread(target=gcnn, args=(number_of_attr , number_of_classes , number_of_colums, full_path_list[4] , store_directory[4])))
#
for t in threads:#jekinoun ta threads
    t.start()
    t.join()#sinexizei o kodikas afou teleiosoun ola ta threads

#############################
print(f'Time taken to run: {time() / 60 - start / 60} minutes')





